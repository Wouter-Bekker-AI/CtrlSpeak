"""Qt's main-thread adapter for the existing CtrlSpeak runtime.

QML receives an explicit public view model, never the settings dictionary,
credentials, captured audio, or the last transcript. Background jobs return
through a queued signal and are discarded when their configuration is stale.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
import sys
import threading
import time
from typing import Callable
import webbrowser
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, Property, QThread, QTimer, Qt, Signal, Slot

from utils import agent_log, agent_routing, config_paths, credential_store
from utils.command_intents import Unavailable
from utils.route_health import status_display_label
from utils.key_phrases import (
    KEY_PHRASE_ACTION_CHOICES,
    KEY_PHRASE_FEEDBACK_CHOICES,
    KEY_PHRASE_MATCH_MODE_CHOICES,
    KEY_PHRASE_ROUTE_CHOICES,
    KEY_PHRASE_SENSITIVITY_CHOICES,
    MAX_KEY_PHRASES,
    SUPPORTED_FEEDBACK_MODES,
    SUPPORTED_MATCH_MODES,
    SUPPORTED_ROUTES,
    SUPPORTED_SENSITIVITIES,
    default_key_phrases,
    entry_to_ui_dict,
    explain_match,
    normalize_key_phrase_entry,
    normalize_phrase,
    validate_target,
)
from utils.passive_listener import check_route_readiness
from utils.keyboard_guide import KEY_LABELS, build_lesson, effective_keys
from utils.languages import WHISPER_LANGUAGES
from utils.transcription_backend import (
    ApiTranscriptionClient, BackendConfig, CHAINS, route_providers, forget_openai_api_key, get_backend_config,
    get_backend_status, get_runtime_backend_config, get_session_openai_api_key,
    persist_openai_api_key, save_backend_config, secure_storage_available,
)
from utils.ui_state import (
    UiPhase, active_route_label, dictation_presentation, format_latency_ms,
    providers_from_capabilities,
)
from utils.ui_preferences import microphone_level_label
from utils.update_manager import (
    UpdateEvent, classify_runtime, get_update_coordinator,
    latest_completed_transfer, sanitize_release_notes, utc_now_iso,
)
from utils.version import APP_VERSION

DEFAULT_MICROPHONE = "System default (OS managed)"
STRATEGIES = {
    "server-default": "Gateway default", "ubuntu-gpu-preferred": "GPU preferred",
    "openai-preferred": "OpenAI preferred", "ubuntu-gpu-only": "GPU only",
    "openai-only": "OpenAI only", "gateway-tiny-only": "Gateway tiny only",
}
AGENT_BAR_HOTKEY_CHOICES = (
    {"id": "ctrl+space", "label": "Ctrl + Space"},
    {"id": "alt+space", "label": "Alt + Space"},
    {"id": "f8", "label": "F8"},
    {"id": "f9", "label": "F9"},
    {"id": "f10", "label": "F10"},
    {"id": "", "label": "Off"},
)
LIVE_NOTICE = (
    "Live Dictation inserts stable phrases, not revisable word-by-word text. It uses "
    "your selected provider route; frequent cloud requests may incur API charges.\n\n"
    "Mute stops new audio retention and text delivery. Editing can leave earlier "
    "results held for Copy/Discard. AnyDesk cannot reveal every remote text field, "
    "so use a blank editor for your first test. No Enter key is sent.\n\nEnable Live Dictation?"
)


def _canonical_provider(value: object) -> str:
    value = str(value or "")
    return "gateway-tiny" if value == "nova-tiny-whisper" else value


def _route_order(strategy: str, capabilities: dict) -> list[str]:
    selected = capabilities.get("default_strategy") if strategy == "server-default" else strategy
    for item in capabilities.get("strategies", []):
        if isinstance(item, dict) and item.get("id") == selected:
            chain = item.get("providers", [])
            if isinstance(chain, list):
                return list(dict.fromkeys(_canonical_provider(p) for p in chain if _canonical_provider(p) in {p for c in CHAINS.values() for p in c}))
    return list(CHAINS.get(strategy, []))


class AuroraBridge(QObject):
    """Live view model, or deterministic presentation-only state when offline.

    Offline verification advertises preview readiness without creating audio,
    keyboard, network, or update adapters. Mutating slots remain disabled; its
    readiness must never be interpreted as a successful microphone test.
    """
    stateChanged = Signal()
    requestAction = Signal(str)
    _jobFinished = Signal(object)
    _googleProgress = Signal(int, str)
    _agentProbed = Signal()
    _updateArrived = Signal(object)

    def __init__(self, parent=None, *, system_module=None, coordinator=None,
                 client_factory=ApiTranscriptionClient, start_timer=True, offline=False):
        super().__init__(parent)
        if system_module is None:
            from utils import system as system_module
        self.system = system_module
        self._client_factory = client_factory
        self._closed = False
        self._offline = offline
        self._state = {}
        self._generation = {kind: 0 for kind in ("microphones", "capabilities", "corrections", "system", "google")}
        self._config_epoch = 0
        self._capabilities = {}
        self._microphones = {DEFAULT_MICROPHONE: None}
        self._guide_mode = "hold"
        self._confirmation = None
        self._mutation_queue = deque()
        self._mutation_running = False
        self._mutation_errors = []
        self._update_handoff_pending = False
        self._update_event = UpdateEvent(0, "idle", "Updates have not been checked in this session.")
        self._last_check_generation = -1
        self._update_runtime = classify_runtime()
        self._coordinator = coordinator or get_update_coordinator(APP_VERSION)
        self._googleProgress.connect(self._google_status, Qt.ConnectionType.QueuedConnection)
        self._agentProbed.connect(self._on_agent_probed, Qt.ConnectionType.QueuedConnection)
        self._jobFinished.connect(self._finish_job, Qt.ConnectionType.QueuedConnection)
        self._updateArrived.connect(self._apply_update, Qt.ConnectionType.QueuedConnection)
        self._update_listener = self._updateArrived.emit
        self._coordinator.add_listener(self._update_listener)
        self._state.update(
            version=APP_VERSION, offlinePresentation=offline, microphones=[DEFAULT_MICROPHONE], microphone=DEFAULT_MICROPHONE,
            microphoneStatus="Choose a microphone or use your operating system default.",
            preferencesStatus="", capabilitiesStatus="Refresh to read authenticated gateway capabilities.",
            providerProfiles=[], routeOrder=[], routeAttempts="No provider attempts reported yet.",
            lastResult="No transcription in this session.", corrections=[], correctionsStatus="Refresh to load correction rules.",
            correctionsBusy=False, systemBusy=False, systemStatus="", modelStatus="", cudaStatus="",
            device="cpu", model="small", cudaSupported=False, cudaInstallSupported=False,
            confirmationTitle="", confirmationMessage="",
        )
        self._state.update(commandsSupported=sys.platform == "win32" and not offline,
                           commandPreview="", commandError="", commands={})
        from utils.command_planner import executable
        self._planner_binary = ""
        self._resume_planner = False
        # This preference is only a comparison value. Never run a path read
        # from settings. The CLI must be independently discovered and signed in.
        with config_paths.settings_lock:
            self._saved_planner = config_paths.settings.get("helium_cli_path", "") if self._state["commandsSupported"] else ""
        self._state.update(heliumSaved=bool(self._saved_planner), workflows=[], workflowStatus="", workflowFailure=False,
                           cliPath=executable() if not offline else "", googleBusy=False,
                           googleStatus="", googleReady=False, decisionStatus="",
                           decisionSaved=False, decisionVaultError=False, decisionCap=1,
                           taskProvider="", effectiveTaskProvider="",
                           taskModel=str(config_paths.DEFAULT_SETTINGS["task_model"]),
                           taskPace="balanced",
                           taskModels=list(config_paths.SUPPORTED_TASK_MODELS), openaiTasksReady=False,
                           agentRouting=self._offline_agent_routing_state(),
                           agentBarHotkey=str(config_paths.DEFAULT_SETTINGS["agent_bar_hotkey"]),
                           agentBarHotkeyChoices=[dict(item) for item in AGENT_BAR_HOTKEY_CHOICES],
                           assistantAutoEnable=True, assistantAutonomousTasks=True, assistantStartListening=True,
                           assistantApprovalMode="dangerous", assistantGeminiScope="desktop",
                           agentLogPath=str(agent_log.default_log_path()),
                           assistantVoiceFollowups=False, assistantSpeakReplies=False,
                           awaitingReply=False, pausedTask=False, replyKind="",
                           persistentCard=False, hasConversation=False,
                           keyPhrasesSupported=not offline,
                           keyPhrasesEnabled=False,
                           keyPhrasesPlaybackSupported=sys.platform == "win32",
                           keyPhrasesPausePlayback=False,
                           keyPhrasesInDictation=True,
                           keyPhrasesRoute="ubuntu-gpu-openai",
                           keyPhrasesRouteChoices=[dict(c) for c in KEY_PHRASE_ROUTE_CHOICES],
                           keyPhrasesFeedback="tick",
                           keyPhrasesFeedbackChoices=[dict(c) for c in KEY_PHRASE_FEEDBACK_CHOICES],
                           keyPhrasesMatchMode="balanced",
                           keyPhrasesMatchModeChoices=[dict(c) for c in KEY_PHRASE_MATCH_MODE_CHOICES],
                           keyPhrasesSensitivity="balanced",
                           keyPhrasesSensitivityChoices=[dict(c) for c in KEY_PHRASE_SENSITIVITY_CHOICES],
                           keyPhraseActionChoices=[dict(c) for c in KEY_PHRASE_ACTION_CHOICES],
                           keyPhrases=[entry_to_ui_dict(item) for item in default_key_phrases()],
                           keyPhrasesRuntimeState="off",
                           keyPhrasesRuntimeLabel="Off",
                           keyPhrasesRouteReady=True,
                           keyPhrasesRouteNotice="",
                           keyPhrasesStatus="",
                           keyPhrasesError="",
                           keyPhrasesDiscardedCount=0,
                           keyPhrasesRecentEvents=[])
        self._pending_auto_enable = False
        self._user_disabled_tasks = False
        self._user_paused_listening = False
        self._user_selected_text_scope = False
        self._awaiting_route_for_tasks = False
        self._boot_logged = False
        if not offline and hasattr(self.system, "commands") and hasattr(self.system.commands, "workflows"):
            self._workflows(self.system.commands.workflows.list)
            if self._state["commandsSupported"]:
                self._read_decision(activate=False)
        self._read_preferences()
        self._read_backend()
        self._pending_auto_enable = bool(not offline and self._state["commandsSupported"] and self._state["assistantAutoEnable"])
        self._maybe_auto_enable_assistant()
        self._apply_update(self._coordinator.snapshot())
        self.selectGuide("hold")
        self.poll()
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.poll)
        if start_timer:
            self._timer.start()
            if not offline:
                self.refreshMicrophones()
                self.refreshSystem()
                if self._state["commandsSupported"] and hasattr(self.system, "commands"):
                    self.refreshAgentRoutesIfStale()

    @Property("QVariantMap", notify=stateChanged)
    def state(self):
        return deepcopy(self._state)

    def _publish(self, **values):
        if self._closed:
            return
        if QThread.currentThread() != self.thread():
            raise RuntimeError("Aurora UI state must be changed on the Qt thread")
        if any(self._state.get(key) != value for key, value in values.items()):
            self._state.update(values)
            self.stateChanged.emit()

    def _status(self, message):
        self._publish(preferencesStatus=str(message))

    def _offline_agent_routing_state(self) -> dict:
        cfg = agent_routing.default_agent_routing()
        routes = []
        for rank, rid in enumerate(cfg["route_order"], start=1):
            meta = agent_routing.ROUTE_META[rid]
            rcfg = cfg["routes"][rid]
            routes.append({
                "id": rid,
                "rank": rank,
                "label": meta["label"],
                "shortLabel": meta["shortLabel"],
                "tier": meta["tier"],
                "tierBadge": meta["tierBadge"],
                "enabled": bool(rcfg["enabled"]),
                "paid": bool(meta["paid"]),
                "paidOptIn": bool(rcfg["paid_opt_in"]),
                "allowPaidFallback": bool(rcfg["allow_paid_fallback"]),
                "model": rcfg["model"],
                "modelLabel": agent_routing.model_label(rid, rcfg["model"]),
                "models": [{"id": mid, "label": mlabel} for mid, mlabel in meta["models"]],
                "capabilities": meta["capabilities"],
                "authKind": meta["authKind"],
                "hasCredential": False,
                "authDetail": "Preview mode (offline)",
                "quotaRemainingPct": -1,
                "quotaResetIso": "",
                "status": "ready",
                "statusLabel": status_display_label(
                    "ready",
                    enabled=bool(rcfg["enabled"]),
                    paid=bool(meta["paid"]),
                    paid_opt_in=bool(rcfg["paid_opt_in"]),
                    has_credential=False,
                    auth_kind=str(meta["authKind"]),
                    probing=False,
                    cli_installed=True,
                ),
                "cooldownRemainingS": 0,
                "lastError": "",
                "eligible": False,
                "testing": False,
                "lastTestOk": False,
                "lastTestLabel": "",
                "lastTestMs": 0,
                "promoCreditUsd": float(rcfg["promo_credit_usd"]),
                "promoExpiry": str(rcfg["promo_expiry"]),
                "promoRemainingUsd": 0.0,
                "spendingLimitUsd": float(rcfg["spending_limit_usd"]),
                "estimatedSpendUsd": 0.0,
                "billedSpendUsd": 0.0,
                "promoUsedUsd": 0.0,
                "calls": 0,
                "inputTokens": 0,
                "outputTokens": 0,
                "avgLatencyMs": 0,
                "lastLatencyMs": 0,
                "successRatePct": -1,
                "recentSuccesses": 0,
                "recentFailures": 0,
                "budgetUsagePct": 0,
                "budgetWarning": False,
                "promoDaysLeft": -1,
                "promoExpiringSoon": False,
            })
        return {
            "mode": cfg["mode"],
            "pinnedRoute": cfg["pinned_route"],
            "activeRoute": "",
            "activeRouteLabel": "No engine ready",
            "activeModel": "",
            "activeModelLabel": "",
            "probingCli": False,
            "fallbackNotice": "",
            "lastFailoverReason": "",
            "visionNotice": "",
            "sttHasOpenAIKey": False,
            "hasLegacyDecisionKey": False,
            "routes": routes,
        }

    def _agent_routing_state(self, *, force_keys: bool = False) -> dict:
        if self._offline:
            return self._offline_agent_routing_state()
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "agent_routing_snapshot"):
            return commands.agent_routing_snapshot(force_keys=force_keys)
        return self._offline_agent_routing_state()

    def _on_agent_probed(self):
        if self._closed:
            return
        self._publish(
            agentRouting=self._agent_routing_state(force_keys=True),
            openaiTasksReady=self._openai_tasks_ready(force=True),
            effectiveTaskProvider=self._effective_task_provider(force=True),
        )
        self._maybe_auto_enable_assistant()
        self._maybe_auto_arm_tasks()
        self.poll()

    def _openai_tasks_ready(self, *, force=False):
        if self._offline:
            return False
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "openai_tasks_ready"):
            return bool(commands.openai_tasks_ready(force=force))
        return False

    def _effective_task_provider(self, *, force=False):
        if self._offline:
            return ""
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "effective_task_provider"):
            resolved = commands.effective_task_provider(force=force)
            if resolved:
                return resolved
        return ""

    def _log_startup_boot(self, commands) -> None:
        if self._boot_logged:
            return
        self._boot_logged = True
        try:
            logger = getattr(self.system, "logger", None) or config_paths.get_logger()
            route = commands.effective_agent_route(force=False) if hasattr(commands, "effective_agent_route") else ""
            logger.info(
                "Startup assistant boot: auto_enable=%s autonomous_pref=%s approval_mode=%s gemini_scope=%s route=%s tasks=%s live=%s",
                bool(self._state.get("assistantAutoEnable")),
                bool(self._state.get("assistantAutonomousTasks")),
                str(self._state.get("assistantApprovalMode", "dangerous")),
                str(self._state.get("assistantGeminiScope", "desktop")),
                route or "none",
                bool(commands.assistant.tasks),
                bool(commands.assistant.live),
            )
        except Exception:
            pass

    def _has_gemini_route(self, commands) -> bool:
        if getattr(getattr(commands, "decision", None), "enabled", False):
            return True
        if hasattr(commands, "effective_agent_route"):
            if commands.effective_agent_route(force=False) in agent_routing.GEMINI_ROUTES:
                return True
        if hasattr(commands, "_has_agent_key"):
            if commands._has_agent_key("gemini_free") or commands._has_agent_key("gemini_paid"):
                return True
        return False

    def _apply_persisted_gemini_scope(self, commands) -> None:
        desired = str(self._state.get("assistantGeminiScope", "desktop") or "desktop")
        if desired == "all":
            desired = "desktop"
        if (commands.assistant.enabled and commands.assistant.tasks
                and not self._user_selected_text_scope
                and commands.assistant.gemini_scope == "text"
                and desired in ("window", "desktop")
                and self._has_gemini_route(commands)):
            commands.set_gemini_scope(desired)

    def _maybe_auto_arm_tasks(self) -> None:
        if (self._closed or self._offline or not self._state.get("commandsSupported")):
            return
        commands = getattr(self.system, "commands", None)
        if commands is None or not bool(getattr(self.system, "client_enabled", False)):
            return
        if not (commands.enabled and commands.assistant.enabled) or commands.assistant.tasks:
            return
        if commands.busy() or commands.ask_only or commands.guide:
            return
        if not self._state.get("assistantAutonomousTasks", True) or self._user_disabled_tasks:
            return
        route = commands.effective_agent_route(force=False) if hasattr(commands, "effective_agent_route") else ""
        if not route:
            return
        restoring = bool(self._state.get("heliumSaved") and self._state.get("googleBusy"))
        if restoring and route == "antigravity_sub" and not commands.planner:
            return
        if not self._awaiting_route_for_tasks and route == "antigravity_sub" and self._state.get("heliumSaved"):
            return
        with commands.lock:
            if commands.assistant.enabled and commands.actions and not commands.busy():
                commands.assistant.tasks = True
        if commands.assistant.tasks:
            self._apply_persisted_gemini_scope(commands)
            if (self._awaiting_route_for_tasks
                    and self._state.get("assistantStartListening", True)
                    and not self._user_paused_listening
                    and not commands.busy()):
                with commands.lock:
                    commands.assistant.live = True
            self._awaiting_route_for_tasks = False
            self._log_startup_boot(commands)

    def _maybe_auto_enable_assistant(self):
        if (self._closed or self._offline or not self._pending_auto_enable
                or not self._state.get("commandsSupported")):
            return
        commands = getattr(self.system, "commands", None)
        if commands is None or not bool(getattr(self.system, "client_enabled", False)):
            return
        if commands.busy():
            return
        if not self._effective_task_provider(force=False):
            return
        self._pending_auto_enable = False
        self._awaiting_route_for_tasks = bool(self._state.get("assistantAutonomousTasks", True) and not self._user_disabled_tasks)
        if not commands.assistant.enabled:
            self.setAssistant(True)
        elif self._state.get("assistantAutonomousTasks", True) and not self._user_disabled_tasks and not commands.assistant.tasks:
            self.setDesktopTasks(True)
        if commands.assistant.tasks:
            self._apply_persisted_gemini_scope(commands)
            self._awaiting_route_for_tasks = False
        if (commands.assistant.enabled
                and self._state.get("assistantStartListening", True)
                and not self._user_paused_listening
                and not commands.busy()
                and not commands.ask_only
                and not commands.guide):
            with commands.lock:
                commands.assistant.live = True
            self.poll()
        self._log_startup_boot(commands)

    def _read_preferences(self):
        with config_paths.settings_lock:
            saved = dict(config_paths.DEFAULT_SETTINGS if self._offline else config_paths.settings)
        primary, secondary = effective_keys(str(saved.get("dictation_primary_key", "ctrl_r")), str(saved.get("dictation_secondary_key", "ctrl_l")))
        provider = str(saved.get("task_provider", "") or "")
        if provider not in config_paths.SUPPORTED_TASK_PROVIDERS:
            provider = ""
        model = str(saved.get("task_model", config_paths.DEFAULT_SETTINGS["task_model"]) or "")
        if model not in config_paths.SUPPORTED_TASK_MODELS:
            model = str(config_paths.DEFAULT_SETTINGS["task_model"])
        hotkey = str(saved.get("agent_bar_hotkey", config_paths.DEFAULT_SETTINGS["agent_bar_hotkey"]) or "")
        if hotkey not in config_paths.SUPPORTED_AGENT_BAR_HOTKEYS:
            hotkey = str(config_paths.DEFAULT_SETTINGS["agent_bar_hotkey"])
        auto_enable = saved.get("assistant_auto_enable", True) is True
        autonomous_tasks = saved.get("assistant_autonomous_tasks", True) is True
        start_listening = saved.get("assistant_start_listening", True) is True
        approval_mode = str(saved.get("assistant_approval_mode", "dangerous") or "dangerous").strip().lower()
        if approval_mode not in config_paths.SUPPORTED_APPROVAL_MODES:
            approval_mode = "dangerous"
        gemini_scope = str(saved.get("assistant_gemini_scope", "desktop") or "desktop").strip().lower()
        if gemini_scope == "all":
            gemini_scope = "desktop"
        if gemini_scope not in ("text", "window", "desktop"):
            gemini_scope = "desktop"
        self._user_disabled_tasks = not autonomous_tasks
        self._user_paused_listening = not start_listening
        self._user_selected_text_scope = (gemini_scope == "text")
        routing_cfg = agent_routing.normalize_agent_routing(saved.get("agent_routing"))
        if not self._offline and hasattr(self.system, "commands"):
            commands = self.system.commands
            if hasattr(commands, "set_approval_mode"):
                try:
                    commands.set_approval_mode(approval_mode)
                except ValueError:
                    pass
            if hasattr(commands, "set_agent_routing") and not commands.busy():
                try:
                    commands.set_agent_routing(routing_cfg, persist=False)
                except Unavailable:
                    pass
            if hasattr(commands, "set_task_provider") and not commands.busy():
                if routing_cfg.get("mode") != "auto" and provider and (commands.task_provider != provider or commands.task_model != model):
                    try:
                        commands.set_task_provider(provider, model)
                    except (Unavailable, ValueError):
                        pass
        self._publish(
            primaryKey=KEY_LABELS[primary], secondaryKey=KEY_LABELS[secondary],
            primaryKeyId=primary, secondaryKeyId=secondary,
            keyChoices=[{"id": key, "label": label} for key, label in KEY_LABELS.items()],
            liveEnabled=saved.get("dictation_live_enabled") is True,
            liveSupported=sys.platform.startswith("win"),
            reducedMotion=saved.get("reduced_motion") is True,
            overlayEnabled=saved.get("overlay_enabled", True) is True,
            audioCuesEnabled=saved.get("audio_cues_enabled", True) is True,
            audioCueVolume=int(saved.get("audio_cue_volume", 30)),
            microphoneDbfs=saved.get("microphone_level_dbfs") is True,
            showWhatsNew=saved.get("show_whats_new_on_update", True) is True,
            updateLastCheck=str(saved.get("last_update_check_at") or "Not yet checked"),
            taskProvider=provider,
            effectiveTaskProvider=self._effective_task_provider(),
            taskModel=model,
            taskPace=saved.get("task_pace", "balanced") if saved.get("task_pace") in config_paths.SUPPORTED_TASK_PACES else "balanced",
            taskModels=list(config_paths.SUPPORTED_TASK_MODELS),
            openaiTasksReady=self._openai_tasks_ready(),
            agentRouting=self._agent_routing_state(),
            agentBarHotkey=hotkey,
            agentBarHotkeyChoices=[dict(item) for item in AGENT_BAR_HOTKEY_CHOICES],
            assistantAutoEnable=auto_enable,
            assistantAutonomousTasks=autonomous_tasks,
            assistantStartListening=start_listening,
            assistantApprovalMode=approval_mode,
            assistantGeminiScope=gemini_scope,
            agentLogPath=str(agent_log.default_log_path()),
            assistantVoiceFollowups=saved.get("assistant_voice_followups") is True,
            assistantSpeakReplies=saved.get("assistant_speak_replies") is True,
            **self._read_key_phrases_fields(saved),
        )

    def _saved_key_phrases(self, saved: dict | None = None) -> list[dict]:
        if self._offline:
            return default_key_phrases()
        if saved is None:
            with config_paths.settings_lock:
                raw = config_paths.settings.get("key_phrases")
        else:
            raw = saved.get("key_phrases")
        if not isinstance(raw, list):
            return default_key_phrases()
        cleaned = []
        for item in raw:
            try:
                cleaned.append(normalize_key_phrase_entry(item, generate_id=False))
            except ValueError:
                continue
        return cleaned

    def _key_phrase_route_status(self, route: str):
        if self._offline:
            return True, "Preview mode — configure key phrases on a live desktop."
        active = get_runtime_backend_config()
        status = check_route_readiness(
            route,
            backend_config=active,
            has_openai_key=self._openai_tasks_ready(),
        )
        return status.ready, status.notice

    def _read_key_phrases_fields(self, saved: dict) -> dict:
        enabled = saved.get("key_phrases_enabled") is True
        in_dictation = saved.get("key_phrases_in_dictation", True) is True
        route = str(saved.get("key_phrases_route", "ubuntu-gpu-openai") or "ubuntu-gpu-openai")
        if route not in SUPPORTED_ROUTES:
            route = "ubuntu-gpu-openai"
        feedback = str(saved.get("key_phrases_feedback", "tick") or "tick")
        if feedback not in SUPPORTED_FEEDBACK_MODES:
            feedback = "tick"
        match_mode = str(saved.get("key_phrases_match_mode", "balanced") or "balanced")
        if match_mode not in SUPPORTED_MATCH_MODES:
            match_mode = "balanced"
        sensitivity = str(saved.get("key_phrases_sensitivity", "balanced") or "balanced")
        if sensitivity not in SUPPORTED_SENSITIVITIES:
            sensitivity = "balanced"
        entries = self._saved_key_phrases(saved)
        route_ready, route_notice = self._key_phrase_route_status(route)
        return dict(
            keyPhrasesEnabled=enabled,
            keyPhrasesPausePlayback=saved.get("key_phrases_pause_playback") is True,
            keyPhrasesInDictation=in_dictation,
            keyPhrasesRoute=route,
            keyPhrasesFeedback=feedback,
            keyPhrasesMatchMode=match_mode,
            keyPhrasesSensitivity=sensitivity,
            keyPhrases=[entry_to_ui_dict(item) for item in entries],
            keyPhrasesRouteReady=route_ready,
            keyPhrasesRouteNotice=route_notice,
        )

    def _sync_passive_listener(self) -> None:
        if self._offline:
            return
        sync_fn = getattr(self.system, "sync_passive_listener_from_settings", None)
        if callable(sync_fn):
            allow_start = bool(getattr(self.system, "client_enabled", False))
            sync_fn(allow_start=allow_start)

    def _key_phrases_runtime_fields(self, *, client_enabled: bool, capture_busy: bool) -> dict:
        if self._offline:
            return dict(
                keyPhrasesRuntimeState="off",
                keyPhrasesRuntimeLabel="Off",
                keyPhrasesRouteReady=True,
                keyPhrasesRouteNotice="Preview mode — configure key phrases on a live desktop.",
                keyPhrasesDiscardedCount=0,
                keyPhrasesRecentEvents=[],
            )
        route = str(self._state.get("keyPhrasesRoute", "ubuntu-gpu-openai") or "ubuntu-gpu-openai")
        route_ready, route_notice = self._key_phrase_route_status(route)
        passive = getattr(self.system, "_passive_listener", None)
        if passive is not None and hasattr(passive, "snapshot"):
            snap = passive.snapshot()
            enabled = bool(self._state.get("keyPhrasesEnabled"))
            if not enabled:
                rt_state, rt_label = "off", "Off"
            elif not client_enabled:
                rt_state, rt_label = "paused_client_off", "Paused · Shortcuts off"
            elif capture_busy:
                rt_state, rt_label = "paused_dictating", "Paused · Dictating"
            elif not route_ready:
                rt_state, rt_label = "unavailable", "Route unavailable"
            else:
                rt_state = str(snap.get("runtimeState") or "armed")
                rt_label = str(snap.get("runtimeLabel") or "Armed")
            return dict(
                keyPhrasesRuntimeState=rt_state,
                keyPhrasesRuntimeLabel=rt_label,
                keyPhrasesRouteReady=route_ready,
                keyPhrasesRouteNotice=route_notice,
                keyPhrasesDiscardedCount=int(snap.get("discardedCount", 0)),
                keyPhrasesRecentEvents=list(snap.get("recentEvents") or []),
            )
        enabled = bool(self._state.get("keyPhrasesEnabled"))
        if not enabled:
            rt_state, rt_label = "off", "Off"
        elif not client_enabled:
            rt_state, rt_label = "paused_client_off", "Paused · Shortcuts off"
        elif capture_busy:
            rt_state, rt_label = "paused_dictating", "Paused · Dictating"
        elif not route_ready:
            rt_state, rt_label = "unavailable", "Route unavailable"
        elif not any(item.get("enabled") for item in self._state.get("keyPhrases", [])):
            rt_state, rt_label = "off", "No active phrases"
        else:
            rt_state, rt_label = "armed", "Armed"
        return dict(
            keyPhrasesRuntimeState=rt_state,
            keyPhrasesRuntimeLabel=rt_label,
            keyPhrasesRouteReady=route_ready,
            keyPhrasesRouteNotice=route_notice,
            keyPhrasesDiscardedCount=0,
            keyPhrasesRecentEvents=[],
        )

    def _read_backend(self):
        if self._offline:
            configured = active = BackendConfig("bundled", "http://127.0.0.1:8765", None, "disabled")
        else:
            configured, active = get_backend_config(), get_runtime_backend_config()
        status = get_backend_status(active)
        if configured != active:
            status = f"Active until restart: {status}\nSaved for next launch: {get_backend_status(configured)}"
        endpoint = urlsplit(active.api_url)
        gateway_label = f"Active runtime gateway · {endpoint.scheme}://{endpoint.hostname or 'configured host'}"
        if endpoint.port:
            gateway_label += f":{endpoint.port}"
        if configured != active:
            gateway_label += " · Saved backend changes apply after restart."
        command_route = "Requires embedded local Whisper in Client + Server mode."
        if active.backend == "api":
            name = STRATEGIES.get(active.provider_strategy, "Custom")
            command_route = f"Active route · {name}. The gateway may retain transcripts."
            if "openai-gpt-transcribe" in route_providers(active.provider_strategy):
                command_route += (" OpenAI API charges may apply to each phrase."
                                  if get_session_openai_api_key() else " No OpenAI key configured.")
        openai_ready = self._openai_tasks_ready(force=True)
        kp_route = str(self._state.get("keyPhrasesRoute", "ubuntu-gpu-openai") or "ubuntu-gpu-openai")
        kp_ready, kp_notice = self._key_phrase_route_status(kp_route)
        self._publish(
            commandRoute=command_route,
            backend=configured.backend, backendStatus=status, apiUrl=configured.api_url,
            apiTokenPresent=bool(configured.api_token), openaiKeyPresent=bool(get_session_openai_api_key()) if not self._offline else False,
            openaiTasksReady=openai_ready,
            keyPhrasesRouteReady=kp_ready,
            keyPhrasesRouteNotice=kp_notice,
            secureStorageAvailable=secure_storage_available() if not self._offline else False,
            feedbackCaptureMethod=configured.feedback_capture_method,
            outputLanguages=list(configured.allowed_output_languages),
            languageChoices=[{"code": code, "label": name} for code, name in sorted(WHISPER_LANGUAGES.items(), key=lambda item: item[1])],
            providerStrategy=configured.provider_strategy,
            strategyChoices=[{"id": key, "label": label} for key, label in STRATEGIES.items()],
            gpuCleanupEnabled=configured.gpu_cleanup_enabled,
            gpuCleanupPreserveFormatting=configured.gpu_cleanup_preserve_formatting,
            routeOrder=_route_order(configured.provider_strategy, self._capabilities),
            correctionsGateway=active.api_url if active.backend == "api" else "Embedded backend",
            correctionsGatewayLabel=gateway_label if active.backend == "api" else "Active runtime uses the embedded backend. Restart to apply saved backend changes.",
            correctionsAvailable=active.backend == "api",
        )

    @Slot()
    def poll(self):
        if self._closed:
            return
        snapshot = self.system.transcription_ui_session.snapshot()
        if not self._offline and hasattr(self.system, "commands"):
            self._maybe_auto_enable_assistant()
            self._maybe_auto_arm_tasks()
            if self._resume_planner and not self.system.commands.busy():
                self._resume_helium()
            snap = self.system.commands.snapshot()
            openai_ready = bool(snap.get("openaiTasksReady"))
            effective = snap.get("effectiveTaskProvider") or self._effective_task_provider()
            self._publish(
                commands=snap,
                taskProvider=snap.get("taskProvider", self._state["taskProvider"]),
                effectiveTaskProvider=effective,
                taskModel=snap.get("taskModel", self._state["taskModel"]),
                openaiTasksReady=openai_ready,
                agentRouting=self._agent_routing_state(),
                awaitingReply=bool(snap.get("awaitingReply")),
                pausedTask=bool(snap.get("pausedTask")),
                replyKind=str(snap.get("replyKind") or ""),
                persistentCard=bool(snap.get("persistentCard")),
                hasConversation=bool(snap.get("hasConversation")),
            )
        status = dict(self.system.get_dictation_status())
        presentation = dictation_presentation(status)
        client_enabled = True if self._offline else bool(self.system.client_enabled)
        phase = snapshot.phase.value
        title, detail = snapshot.headline, snapshot.detail
        if snapshot.phase == UiPhase.IDLE:
            if client_enabled:
                title, detail = "Ready to dictate", f"Hold {self._state['primaryKey']} to start speaking."
            else:
                title, detail = "Microphone shortcuts are off", "Start the client in System to enable keyboard dictation."
        elif snapshot.phase == UiPhase.RECORDING:
            detail = f"Release {self._state['primaryKey']} to transcribe."
        if presentation.active or presentation.pending_count or presentation.notice:
            title, detail = presentation.headline.capitalize(), presentation.detail
            if presentation.active:
                detail += " · " + presentation.hint
            if presentation.muted:
                phase = "muted"
        level = float(snapshot.level_fraction)
        level = max(0., min(100., level * 100.)) if math.isfinite(level) else 0.
        if presentation.freeze_waveform:
            level = 0.
        retained = self.system.has_failed_recording()
        values = dict(
            phase=phase, title=title, detail=detail, micLevel=level,
            micLevelLabel="MUTED" if presentation.muted else "PAUSED" if presentation.freeze_waveform else microphone_level_label(snapshot.level_dbfs),
            sessionActive=presentation.active, sessionMuted=presentation.muted,
            sessionMode=presentation.mode, pendingCount=presentation.pending_count,
            canCancel=bool(snapshot.can_cancel or presentation.active),
            canFinish=bool(presentation.active and presentation.mode != "hold" and not status.get("finishing")),
            captureBusy=bool(self._update_handoff_pending or self.system.is_transcription_busy() or presentation.active or snapshot.can_cancel or presentation.pending_count),
            lastTextAvailable=self.system.has_last_transcript(), failedRecording=retained,
            failedRecordingStatus=self.system.failed_recording_status() if retained else "",
            canRetryFailed=bool(retained and self.system.can_retry_failed_recording()),
            clientEnabled=client_enabled,
            readinessLabel="READY" if client_enabled else "SHORTCUTS OFF",
        )
        values.update(self._key_phrases_runtime_fields(
            client_enabled=client_enabled,
            capture_busy=values["captureBusy"],
        ))
        if snapshot.provider:
            values.update(lastResult=f"{snapshot.detail} · {snapshot.provider.display_name} · {snapshot.provider.latency_label}",
                          routeAttempts=" · ".join(f"{a.display_name}: {a.duration_label} ({a.outcome.value})" for a in snapshot.attempts),
                          lastRoute=active_route_label(snapshot.attempts))
            last_attempts = {_canonical_provider(a.provider_id): f"Last request {a.duration_label} · {a.outcome.value}" for a in snapshot.attempts}
            values["providerProfiles"] = [dict(p, lastRequestLabel=last_attempts.get(p["id"], p["lastRequestLabel"])) for p in self._state["providerProfiles"]]
        self._publish(**values)

    @Slot(str)
    def practiceCommand(self, text):
        from utils.command_workflows import Workflows
        model = Workflows() if self._offline else self.system.commands.workflows
        self._publish(commandPreview=model.practice(text) if text else "")

    def _workflows(self, work, notice=""):
        try:
            rows = work()
            self._publish(workflows=[dict(name=name, steps=list(steps)) for name, steps in rows.items()],
                          workflowStatus=notice, workflowFailure=False)
            return True
        except Unavailable as error:
            self._publish(workflowStatus=str(error), workflowFailure=True)
            return False

    @Slot(str, "QVariantList", str, result=bool)
    def saveWorkflow(self, name, steps, previous):
        if self._offline or self.system.commands.busy():
            return False
        return self._workflows(lambda: self.system.commands.workflows.save(name, steps, previous),
                               "Saved on this computer.")

    @Slot(str, result=bool)
    def deleteWorkflow(self, name):
        if self._offline or self.system.commands.busy():
            return False
        return self._workflows(lambda: self.system.commands.workflows.remove(name), "Workflow removed.")

    @Slot(bool, bool, bool, str)
    def setCommands(self, enabled, actions, read, key):
        if not self._state["commandsSupported"]:
            return
        try:
            commands = self.system.commands
            starting = enabled and not commands.enabled
            commands.configure(enabled, actions, read, key)
            self._publish(commandError="")
            if starting:
                if self._state["decisionSaved"]:
                    self._read_decision(activate=True)
                if self._saved_planner and not self._state["googleBusy"]:
                    self._resume_planner = True
            elif not enabled:
                self._resume_planner = False
                self._publish(decisionStatus="", googleStatus="")
        except ValueError as error:
            self._publish(commandError=str(error))
        self.poll()

    @Slot(str, result=bool)
    def runAssistantText(self, text):
        if not self._state["commandsSupported"]:
            return False
        started = self.system.commands.run_text(text)
        self._publish(commandError="" if started else "Pause listening and finish the current request first.")
        return started

    @Slot(str, result=bool)
    def runAgentPrompt(self, text):
        if not self._state["commandsSupported"]:
            return False
        prompt = str(text or "").strip()
        if not prompt or len(prompt) > 600:
            self._publish(commandError="Enter a prompt up to 600 characters.")
            return False
        c = self.system.commands
        if c.busy() or not self.system.client_enabled:
            self._publish(commandError="Start the client and finish the current request first.")
            return False
        if not c.assistant.enabled:
            self.setAssistant(True)
            if not c.assistant.enabled:
                return False
            self.setDesktopTasks(True)
        started = c.run_text(prompt)
        self._publish(commandError="" if started else "Pause listening and finish the current request first.")
        self.poll()
        return started

    @Slot()
    def stopAgent(self):
        if self._state["commandsSupported"]:
            self.system.commands.cancel()
            self.poll()

    @Slot(result=bool)
    def copyTaskReport(self):
        if self._offline:
            return False
        from PySide6.QtGui import QGuiApplication
        text = self.system.commands.task_report()
        if not text:
            return False
        try:
            clipboard = QGuiApplication.clipboard()
            clipboard.setText(text)
            return clipboard.text() == text
        except (OSError, RuntimeError):
            return False

    @Slot(result=bool)
    def copyDiagnosticReport(self):
        if self._offline:
            return False
        commands = getattr(self.system, "commands", None)
        if commands is None or not hasattr(commands, "diagnostic_bundle"):
            return False
        from PySide6.QtGui import QGuiApplication
        text = commands.diagnostic_bundle()
        if not text:
            return False
        try:
            clipboard = QGuiApplication.clipboard()
            clipboard.setText(text)
            return clipboard.text() == text
        except (OSError, RuntimeError):
            return False

    @Slot(result=bool)
    def clearCommandActivity(self):
        if self._offline or not self.system.commands.clear_activity():
            return False
        self.poll()
        return True

    @Slot()
    def clearConversation(self):
        if self._state["commandsSupported"]:
            self.system.commands.clear_conversation()
            self.poll()

    @Slot()
    def openAgentBar(self):
        if self._closed:
            return
        if not self._offline and self._state["commandsSupported"] and hasattr(self.system, "commands"):
            c = self.system.commands
            if not c.assistant.enabled and bool(getattr(self.system, "client_enabled", False)) and not c.busy():
                self.setAssistant(True)
        self.requestAction.emit("openAgentBar")

    def _mutate_agent_routing(self, mutator: Callable[[dict], dict]) -> bool:
        if self._offline:
            return False
        commands = getattr(self.system, "commands", None)
        if commands is None or not hasattr(commands, "set_agent_routing"):
            return False
        if commands.busy():
            self._publish(commandError="Finish the current request before changing AI routing.")
            return False
        try:
            current = agent_routing.normalize_agent_routing(commands.agent_routing)
            updated = agent_routing.normalize_agent_routing(mutator(current))
            self._persist({"agent_routing": updated})
            commands.set_agent_routing(updated, persist=False)
            self._publish(
                agentRouting=self._agent_routing_state(force_keys=True),
                effectiveTaskProvider=self._effective_task_provider(force=True),
                openaiTasksReady=self._openai_tasks_ready(force=True),
                commandError="",
            )
            self.poll()
            return True
        except (ValueError, Unavailable) as error:
            self._publish(commandError=str(error))
            return False

    @Slot(str, str, result=bool)
    def setAgentRoutingMode(self, mode, pinnedRoute):
        m = str(mode or "auto").strip().lower()
        p = str(pinnedRoute or "").strip().lower()
        if m not in agent_routing.SUPPORTED_ROUTING_MODES:
            self._publish(commandError="Choose Auto or Pinned routing mode.")
            return False
        if m == "pinned":
            if p not in agent_routing.ROUTE_META:
                self._publish(commandError="Select a valid desktop agent route to pin.")
                return False
            commands = getattr(self.system, "commands", None)
            if commands is not None:
                rcfg = (commands.agent_routing.get("routes") or {}).get(p) or {}
                if agent_routing.is_paid_route(p) and not rcfg.get("paid_opt_in"):
                    self._publish(commandError="Opt in to this paid API route before pinning it.")
                    return False

        def _update(cfg):
            cfg["mode"] = m
            cfg["pinned_route"] = p if m == "pinned" else ""
            return cfg

        return self._mutate_agent_routing(_update)

    @Slot(str, str, result=bool)
    def moveAgentRoute(self, routeId, direction):
        rid = str(routeId or "").strip().lower()
        dir_str = str(direction or "").strip().lower()
        return self._mutate_agent_routing(lambda cfg: agent_routing.move_route_in_order(cfg, rid, dir_str))

    @Slot(str, bool, result=bool)
    def setAgentRouteEnabled(self, routeId, enabled):
        rid = str(routeId or "").strip().lower()
        if rid not in agent_routing.ROUTE_META or not isinstance(enabled, bool):
            self._publish(commandError="Unknown desktop agent route.")
            return False

        def _update(cfg):
            entry = cfg["routes"][rid]
            if enabled and agent_routing.is_paid_route(rid) and not entry.get("paid_opt_in"):
                raise ValueError("Opt in to paid API billing before enabling this route.")
            entry["enabled"] = enabled
            if not enabled and agent_routing.is_paid_route(rid):
                entry["allow_paid_fallback"] = False
            return cfg

        return self._mutate_agent_routing(_update)

    @Slot(str, str, result=bool)
    def setAgentRouteModel(self, routeId, modelId):
        rid = str(routeId or "").strip().lower()
        mid = str(modelId or "").strip()
        if rid not in agent_routing.ROUTE_META:
            self._publish(commandError="Unknown desktop agent route.")
            return False
        if mid not in agent_routing.supported_model_ids(rid):
            self._publish(commandError="Choose a supported model for this route.")
            return False

        def _update(cfg):
            cfg["routes"][rid]["model"] = mid
            return cfg

        return self._mutate_agent_routing(_update)

    @Slot(str, bool, bool, result=bool)
    def setAgentPaidPolicy(self, routeId, paidOptIn, allowPaidFallback):
        rid = str(routeId or "").strip().lower()
        if rid not in agent_routing.PAID_ROUTE_IDS or not isinstance(paidOptIn, bool) or not isinstance(allowPaidFallback, bool):
            self._publish(commandError="Paid policy applies only to Gemini Paid and OpenAI Paid routes.")
            return False

        def _update(cfg):
            entry = cfg["routes"][rid]
            entry["paid_opt_in"] = paidOptIn
            if paidOptIn:
                entry["enabled"] = True
                entry["allow_paid_fallback"] = allowPaidFallback
            else:
                entry["enabled"] = False
                entry["allow_paid_fallback"] = False
                if cfg["mode"] == "pinned" and cfg["pinned_route"] == rid:
                    cfg["mode"] = "auto"
                    cfg["pinned_route"] = ""
            return cfg

        return self._mutate_agent_routing(_update)

    @Slot(str, float, str, float, result=bool)
    def setAgentRouteBudget(self, routeId, promoCreditUsd, promoExpiry, spendingLimitUsd):
        rid = str(routeId or "").strip().lower()
        if rid not in agent_routing.PAID_ROUTE_IDS:
            self._publish(commandError="Budgets apply only to paid API routes.")
            return False
        try:
            expiry = agent_routing.valid_expiry_date(promoExpiry)
            promo = float(promoCreditUsd)
            limit = float(spendingLimitUsd)
            if not (math.isfinite(promo) and 0.0 <= promo <= 10_000.0):
                raise ValueError("Promotional credit must be between $0 and $10,000.")
            if not (math.isfinite(limit) and 0.0 <= limit <= 10_000.0):
                raise ValueError("Spending limit must be between $0 and $10,000.")
        except (TypeError, ValueError) as error:
            self._publish(commandError=str(error))
            return False

        def _update(cfg):
            entry = cfg["routes"][rid]
            entry["promo_credit_usd"] = round(promo, 2)
            entry["promo_expiry"] = expiry
            entry["spending_limit_usd"] = round(limit, 2)
            return cfg

        return self._mutate_agent_routing(_update)

    @Slot(str, result=bool)
    def resetAgentRouteSpend(self, routeId):
        if self._offline:
            return False
        rid = str(routeId or "").strip().lower()
        if rid not in agent_routing.ROUTE_META:
            return False
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "route_health"):
            try:
                commands.route_health.reset_spend(rid)
            except Unavailable as error:
                self._publish(agentRouting=self._agent_routing_state(), commandError=str(error))
                return False
            self._publish(agentRouting=self._agent_routing_state(), commandError="")
            self.poll()
            return True
        return False

    @Slot(str, result=bool)
    def resetAgentRouteCooldown(self, routeId):
        if self._offline:
            return False
        rid = str(routeId or "").strip().lower()
        if rid not in agent_routing.ROUTE_META:
            return False
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "route_health"):
            commands.route_health.reset_cooldown(rid)
            self._publish(agentRouting=self._agent_routing_state(), commandError="")
            self.poll()
            return True
        return False

    @Slot(str, str, result=bool)
    def saveAgentRouteKey(self, routeId, key):
        if self._offline:
            return False
        rid = str(routeId or "").strip().lower()
        if rid not in credential_store.AGENT_CREDENTIAL_TARGETS:
            self._publish(commandError="This route does not use an API key.")
            return False
        try:
            credential_store.save_agent_api_key(rid, str(key or ""))
            commands = getattr(self.system, "commands", None)
            if commands is not None:
                if hasattr(commands, "invalidate_route_key_cache"):
                    commands.invalidate_route_key_cache(rid)
                if hasattr(commands, "route_health"):
                    commands.route_health.reset_cooldown(rid)
                if rid in agent_routing.GEMINI_ROUTES:
                    self._apply_persisted_gemini_scope(commands)
            self._publish(
                agentRouting=self._agent_routing_state(force_keys=True),
                openaiTasksReady=self._openai_tasks_ready(force=True),
                effectiveTaskProvider=self._effective_task_provider(force=True),
                commandError="",
            )
            self.poll()
            return True
        except credential_store.CredentialStorageError as error:
            self._publish(commandError=str(error))
            return False

    @Slot(str, result=bool)
    def clearAgentRouteKey(self, routeId):
        if self._offline:
            return False
        rid = str(routeId or "").strip().lower()
        if rid not in credential_store.AGENT_CREDENTIAL_TARGETS:
            return False
        try:
            credential_store.delete_agent_api_key(rid)
            commands = getattr(self.system, "commands", None)
            if commands is not None and hasattr(commands, "invalidate_route_key_cache"):
                commands.invalidate_route_key_cache(rid)
            self._publish(
                agentRouting=self._agent_routing_state(force_keys=True),
                openaiTasksReady=self._openai_tasks_ready(force=True),
                effectiveTaskProvider=self._effective_task_provider(force=True),
                commandError="",
            )
            self.poll()
            return True
        except credential_store.CredentialStorageError as error:
            self._publish(commandError=str(error))
            return False

    @Slot(result=bool)
    def copySttOpenAIKeyToAgent(self):
        if self._offline:
            return False
        try:
            copied = credential_store.copy_stt_openai_key_to_agent()
            if not copied:
                self._publish(commandError="No Dictation OpenAI API key is saved to copy.")
                return False
            commands = getattr(self.system, "commands", None)
            if commands is not None:
                if hasattr(commands, "invalidate_route_key_cache"):
                    commands.invalidate_route_key_cache("openai_paid")
                if hasattr(commands, "route_health"):
                    commands.route_health.reset_cooldown("openai_paid")
            self._publish(
                agentRouting=self._agent_routing_state(force_keys=True),
                openaiTasksReady=self._openai_tasks_ready(force=True),
                commandError="",
            )
            self.poll()
            return True
        except credential_store.CredentialStorageError as error:
            self._publish(commandError=str(error))
            return False

    @Slot(str, result=bool)
    def importLegacyGeminiKeyToAgent(self, routeId):
        if self._offline:
            return False
        rid = str(routeId or "").strip().lower()
        try:
            imported = credential_store.import_legacy_gemini_key_to_agent(rid)
            if not imported:
                self._publish(commandError="No saved legacy Decision 2 Gemini key was found.")
                return False
            commands = getattr(self.system, "commands", None)
            if commands is not None:
                if hasattr(commands, "invalidate_route_key_cache"):
                    commands.invalidate_route_key_cache(rid)
                if hasattr(commands, "route_health"):
                    commands.route_health.reset_cooldown(rid)
                if rid in agent_routing.GEMINI_ROUTES:
                    self._apply_persisted_gemini_scope(commands)
            self._publish(agentRouting=self._agent_routing_state(force_keys=True), commandError="")
            self.poll()
            return True
        except credential_store.CredentialStorageError as error:
            self._publish(commandError=str(error))
            return False

    def _start_cli_probe(self, *, force: bool, min_interval_s: float = 60.0) -> bool:
        if self._offline:
            return False
        commands = getattr(self.system, "commands", None)
        if commands is None:
            return False

        def _done():
            if not self._closed:
                self._agentProbed.emit()

        if hasattr(commands, "probe_cli_routes_async"):
            started = bool(
                commands.probe_cli_routes_async(
                    force=force,
                    min_interval_s=min_interval_s,
                    on_done=_done,
                )
            )
            if started:
                self._publish(agentRouting=self._agent_routing_state())
            return started

        if not hasattr(commands, "refresh_route_probes"):
            return False

        def _probe():
            try:
                commands.refresh_route_probes()
            except Exception:
                pass
            _done()

        threading.Thread(target=_probe, daemon=True, name="CtrlSpeakAgentProbe").start()
        return True

    @Slot()
    def refreshAgentRoutes(self):
        self._start_cli_probe(force=True, min_interval_s=0.0)

    @Slot()
    def refreshAgentRoutesIfStale(self):
        self._start_cli_probe(force=False, min_interval_s=60.0)

    @Slot(bool, result=bool)
    def confirmGeminiFreeTier(self, checked):
        if self._offline:
            return False
        try:
            self.system.commands.confirm_gemini_free_tier(checked)
            self._publish(commandError="")
            self._on_agent_probed()
            return True
        except (credential_store.CredentialStorageError, Unavailable) as error:
            self._publish(commandError=str(error))
            return False

    @Slot(str, result=bool)
    def testAgentRoute(self, routeId):
        return self._start_agent_test(routeId, generate=False)

    @Slot(str, result=bool)
    def testGeminiGeneration(self, routeId):
        if routeId not in agent_routing.GEMINI_ROUTES:
            return False
        return self._start_agent_test(routeId, generate=True)

    def _start_agent_test(self, routeId, *, generate):
        if self._offline:
            return False
        rid = str(routeId or "").strip().lower()
        if rid not in agent_routing.ROUTE_META:
            self._publish(commandError="Unknown desktop agent route.")
            return False
        commands = getattr(self.system, "commands", None)
        if commands is None or not hasattr(commands, "test_agent_route"):
            return False
        rcfg = (getattr(commands, "agent_routing", None) or {}).get("routes", {}).get(rid) or {}
        if agent_routing.is_paid_route(rid) and not rcfg.get("paid_opt_in"):
            msg = "Enable Paid Opt-In before testing."
            if hasattr(commands, "set_route_test_result"):
                commands.set_route_test_result(rid, False, msg, 0)
            self._publish(agentRouting=self._agent_routing_state(), commandError=msg)
            return False
        if generate and rid == "gemini_free":
            from utils.task_gemini import active_free_key
            if not credential_store.gemini_free_confirmed(active_free_key(commands)):
                self._publish(commandError="Check the project in AI Studio and confirm Free Tier first.")
                return False
        if hasattr(commands, "begin_route_test") and not commands.begin_route_test(rid):
            return False
        self._publish(agentRouting=self._agent_routing_state(), commandError="")

        def _worker():
            try:
                commands.test_agent_route(rid, generate=generate)
            except Exception:
                if hasattr(commands, "set_route_test_result"):
                    commands.set_route_test_result(rid, False, "Route test failed.", 0)
            if not self._closed:
                self._agentProbed.emit()

        threading.Thread(target=_worker, daemon=True, name="CtrlSpeakRouteTest").start()
        return True

    @Slot()
    def dismissAgentFallbackNotice(self):
        if self._offline:
            return
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "dismiss_fallback_notice"):
            commands.dismiss_fallback_notice()
            self._publish(agentRouting=self._agent_routing_state())
            self.poll()

    @Slot()
    def dismissVisionNotice(self):
        if self._offline:
            return
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "dismiss_vision_notice"):
            commands.dismiss_vision_notice()
            self._publish(agentRouting=self._agent_routing_state())
            self.poll()

    @Slot(str)
    def setTaskProvider(self, provider):
        if self._offline:
            return
        value = str(provider or "").strip().lower()
        if value not in config_paths.SUPPORTED_TASK_PROVIDERS:
            self._publish(commandError="Choose OpenAI, Gemini, Helium, or Auto.")
            return
        commands = getattr(self.system, "commands", None)
        if commands is not None and commands.busy():
            self._publish(commandError="Finish the current request before changing the task engine.")
            return
        try:
            self._persist({"task_provider": value})
            if commands is not None and hasattr(commands, "set_task_provider"):
                commands.set_task_provider(value)
            self._publish(taskProvider=value, commandError="", openaiTasksReady=self._openai_tasks_ready(force=True))
        except (ValueError, Unavailable) as error:
            self._publish(commandError=str(error))
        self.poll()

    @Slot(str)
    def setTaskModel(self, model):
        if self._offline:
            return
        value = str(model or "").strip()
        if value not in config_paths.SUPPORTED_TASK_MODELS:
            self._publish(commandError="Choose a supported OpenAI task model.")
            return
        commands = getattr(self.system, "commands", None)
        if commands is not None and commands.busy():
            self._publish(commandError="Finish the current request before changing the task model.")
            return
        try:
            self._persist({"task_model": value})
            if commands is not None and hasattr(commands, "set_task_provider"):
                commands.set_task_provider(commands.task_provider, value)
            self._publish(taskModel=value, commandError="")
        except (ValueError, Unavailable) as error:
            self._publish(commandError=str(error))
        self.poll()

    @Slot(str, result=bool)
    def setTaskPace(self, pace):
        if self._offline:
            return False
        commands = getattr(self.system, "commands", None)
        if commands is not None and commands.busy():
            self._publish(commandError="Finish this request before changing the pace.")
            return False
        if pace not in config_paths.SUPPORTED_TASK_PACES:
            self._publish(commandError="Choose Quick, Balanced or Precise.")
            return False
        try:
            self._persist({"task_pace": pace})
        except ValueError as error:
            self._publish(commandError=str(error))
            return False
        if commands is not None and hasattr(commands, "discard_capture"):
            commands.discard_capture()
        self._publish(taskPace=pace, commandError="")
        return True

    @Slot(str)
    def setAgentBarHotkey(self, hotkey):
        if self._offline:
            return
        value = str(hotkey or "").strip().lower()
        if value not in config_paths.SUPPORTED_AGENT_BAR_HOTKEYS:
            self._publish(commandError="Choose a supported Agent Bar shortcut.")
            return
        if value and value in (self._state.get("primaryKeyId"), self._state.get("secondaryKeyId")):
            msg = "Choose a different Agent Bar shortcut from both dictation keys."
            self._publish(commandError=msg)
            self._status(msg)
            return
        try:
            self._persist({"agent_bar_hotkey": value})
            self._publish(agentBarHotkey=value, commandError="")
            self._status("Agent bar shortcut saved.")
        except ValueError as error:
            self._publish(commandError=str(error))
            self._status(str(error))

    @Slot("QVariantMap", result=bool)
    def saveKeyPhrasesConfig(self, values):
        if self._offline:
            return False
        values = dict(values)
        changes = {}
        try:
            if "enabled" in values:
                if not isinstance(values["enabled"], bool):
                    raise ValueError("Always-on listener setting must be true or false.")
                changes["key_phrases_enabled"] = values["enabled"]
            if "pausePlayback" in values:
                if not isinstance(values["pausePlayback"], bool):
                    raise ValueError("Choose whether to pause during playback.")
                changes["key_phrases_pause_playback"] = values["pausePlayback"]
            if "inDictation" in values:
                if not isinstance(values["inDictation"], bool):
                    raise ValueError("Dictation interception setting must be true or false.")
                changes["key_phrases_in_dictation"] = values["inDictation"]
            if "route" in values:
                route = str(values["route"] or "").strip()
                if route not in SUPPORTED_ROUTES:
                    raise ValueError("Choose a supported key-phrase recognition route.")
                changes["key_phrases_route"] = route
            if "feedback" in values:
                fb = str(values["feedback"] or "").strip()
                if fb not in SUPPORTED_FEEDBACK_MODES:
                    raise ValueError("Choose Subtle audio tick, Tick + brief toast, or Silent.")
                changes["key_phrases_feedback"] = fb
            if "matchMode" in values:
                mode = str(values["matchMode"] or "").strip()
                if mode not in SUPPORTED_MATCH_MODES:
                    raise ValueError("Choose Balanced or Strict matching.")
                changes["key_phrases_match_mode"] = mode
            if "sensitivity" in values:
                sens = str(values["sensitivity"] or "").strip()
                if sens not in SUPPORTED_SENSITIVITIES:
                    raise ValueError("Choose Snappy, Balanced, or Strict noisy room sensitivity.")
                changes["key_phrases_sensitivity"] = sens
            if changes:
                self._persist(changes)
                self._sync_passive_listener()
            self._read_preferences()
            self._publish(keyPhrasesStatus="Key-phrase settings saved.", keyPhrasesError="")
            self.poll()
            return True
        except ValueError as error:
            self._publish(keyPhrasesError=str(error))
            return False

    @Slot(bool, result=bool)
    def setKeyPhrasesEnabled(self, enabled):
        if not isinstance(enabled, bool):
            return False
        return self.saveKeyPhrasesConfig({"enabled": enabled})

    @Slot("QVariantMap", result=bool)
    def saveKeyPhrase(self, entry):
        if self._offline:
            return False
        raw = dict(entry)
        try:
            normalized = normalize_key_phrase_entry(raw, generate_id=True)
        except ValueError as error:
            self._publish(keyPhrasesError=str(error))
            return False
        current = self._saved_key_phrases()
        existing_idx = next((i for i, item in enumerate(current) if item["id"] == normalized["id"]), None)
        new_norm = normalize_phrase(normalized["phrase"])
        for i, item in enumerate(current):
            if i == existing_idx:
                continue
            if normalize_phrase(item["phrase"]) == new_norm:
                self._publish(keyPhrasesError="A key phrase with that wording already exists.")
                return False
        updated = [dict(item) for item in current]
        if existing_idx is not None:
            updated[existing_idx] = normalized
            notice = "Key phrase updated."
        else:
            if len(updated) >= MAX_KEY_PHRASES:
                self._publish(keyPhrasesError=f"You can store at most {MAX_KEY_PHRASES} key phrases.")
                return False
            updated.append(normalized)
            notice = "Key phrase added."
        try:
            self._persist({"key_phrases": updated})
            self._sync_passive_listener()
        except ValueError as error:
            self._publish(keyPhrasesError=str(error))
            return False
        self._publish(
            keyPhrases=[entry_to_ui_dict(item) for item in updated],
            keyPhrasesStatus=notice,
            keyPhrasesError="",
        )
        self.poll()
        return True

    @Slot(str, result=bool)
    def deleteKeyPhrase(self, phraseId):
        if self._offline:
            return False
        target_id = str(phraseId or "").strip()
        current = self._saved_key_phrases()
        updated = [dict(item) for item in current if item["id"] != target_id]
        if len(updated) == len(current):
            self._publish(keyPhrasesError="Key phrase was not found.")
            return False
        try:
            self._persist({"key_phrases": updated})
            self._sync_passive_listener()
        except ValueError as error:
            self._publish(keyPhrasesError=str(error))
            return False
        self._publish(
            keyPhrases=[entry_to_ui_dict(item) for item in updated],
            keyPhrasesStatus="Key phrase removed.",
            keyPhrasesError="",
        )
        self.poll()
        return True

    @Slot(str, bool, result=bool)
    def toggleKeyPhrase(self, phraseId, enabled):
        if self._offline or not isinstance(enabled, bool):
            return False
        target_id = str(phraseId or "").strip()
        current = self._saved_key_phrases()
        updated = []
        found = False
        for item in current:
            copy_item = dict(item)
            if copy_item["id"] == target_id:
                copy_item["enabled"] = enabled
                found = True
            updated.append(copy_item)
        if not found:
            self._publish(keyPhrasesError="Key phrase was not found.")
            return False
        try:
            self._persist({"key_phrases": updated})
            self._sync_passive_listener()
        except ValueError as error:
            self._publish(keyPhrasesError=str(error))
            return False
        self._publish(
            keyPhrases=[entry_to_ui_dict(item) for item in updated],
            keyPhrasesStatus="Key phrase enabled." if enabled else "Key phrase paused.",
            keyPhrasesError="",
        )
        self.poll()
        return True

    @Slot(result=bool)
    def resetKeyPhrases(self):
        if self._offline:
            return False
        presets = default_key_phrases()
        try:
            self._persist({"key_phrases": presets})
            self._sync_passive_listener()
        except ValueError as error:
            self._publish(keyPhrasesError=str(error))
            return False
        self._publish(
            keyPhrases=[entry_to_ui_dict(item) for item in presets],
            keyPhrasesStatus="Starter key phrases restored.",
            keyPhrasesError="",
        )
        self.poll()
        return True

    @Slot(str, result="QVariantMap")
    def validateKeyPhraseTarget(self, target):
        return validate_target(target).to_ui_dict()

    @Slot(str, result="QVariantMap")
    def dryRunKeyPhrase(self, text):
        entries = self._saved_key_phrases()
        mode = str(self._state.get("keyPhrasesMatchMode", "balanced") or "balanced")
        return explain_match(text, entries, match_mode=mode).to_ui_dict()

    @Slot()
    def clearKeyPhraseEvents(self):
        passive = getattr(self.system, "_passive_listener", None)
        if passive is not None and hasattr(passive, "clear_events"):
            passive.clear_events()
        self._publish(keyPhrasesDiscardedCount=0, keyPhrasesRecentEvents=[])

    @Slot(bool)
    def setAssistantAutoEnable(self, enabled):
        if self._offline:
            return
        if not isinstance(enabled, bool):
            return
        try:
            self._persist({"assistant_auto_enable": enabled})
            self._pending_auto_enable = False
            self._publish(assistantAutoEnable=enabled)
            self._status("Assistant startup preference saved.")
        except ValueError as error:
            self._status(str(error))

    @Slot(bool)
    def setAssistantStartListening(self, enabled):
        if self._offline or not isinstance(enabled, bool):
            return
        try:
            self._persist({"assistant_start_listening": enabled})
            self._user_paused_listening = not enabled
            self._publish(assistantStartListening=enabled, commandError="")
            c = getattr(self.system, "commands", None)
            if c is not None and c.enabled and c.assistant.enabled and not c.busy():
                if enabled and not c.ask_only and not c.guide:
                    with c.lock:
                        c.assistant.live = True
                elif not enabled:
                    c.pause_listening()
            self._status("Assistant listening preference saved.")
        except ValueError as error:
            self._publish(commandError=str(error))
            self._status(str(error))
        self.poll()

    @Slot(str)
    def setAssistantApprovalMode(self, mode):
        if self._offline:
            return
        value = str(mode or "").strip().lower()
        if value not in config_paths.SUPPORTED_APPROVAL_MODES:
            self._publish(commandError="Choose No approval, Dangerous only, or Every action.")
            return
        try:
            self._persist({"assistant_approval_mode": value})
            c = getattr(self.system, "commands", None)
            if c is not None and hasattr(c, "set_approval_mode"):
                c.set_approval_mode(value)
            self._publish(assistantApprovalMode=value, commandError="")
            self._status("Action approval mode saved.")
        except ValueError as error:
            self._publish(commandError=str(error))
            self._status(str(error))
        self.poll()

    @Slot(bool)
    def setAssistantVoiceFollowups(self, enabled):
        if self._offline or not self._state["commandsSupported"] or not isinstance(enabled, bool):
            return
        commands = self.system.commands
        if not enabled and commands.followup_until:
            commands.pause_listening()
        try:
            self._persist({"assistant_voice_followups": enabled})
            self._publish(assistantVoiceFollowups=enabled, commandError="")
        except ValueError as error:
            self._publish(commandError=str(error))
        self.poll()

    @Slot(bool)
    def setAssistantSpeakReplies(self, enabled):
        if self._offline or not self._state["commandsSupported"] or not isinstance(enabled, bool):
            return
        if not enabled:
            self.system.commands.speaker.stop()
        try:
            self._persist({"assistant_speak_replies": enabled})
            self._publish(assistantSpeakReplies=enabled, commandError="")
        except ValueError as error:
            self._publish(commandError=str(error))
        self.poll()

    @Slot(bool)
    def setAssistant(self, enabled):
        if not self._state["commandsSupported"]:
            return
        c = self.system.commands
        if not enabled:
            self._pending_auto_enable = False
        if enabled and (c.busy() or not self.system.client_enabled):
            self._publish(commandError="Start the client and finish the current request first.")
            return
        self._pending_auto_enable = False
        self.setCommands(enabled, enabled, enabled, c.key)
        if not self._state["commandError"]:
            with c.lock:
                c.assistant.enabled = bool(enabled and c.enabled)
            if enabled and c.assistant.enabled:
                if self._state.get("assistantAutonomousTasks", True) and not self._user_disabled_tasks:
                    self.setDesktopTasks(True)
                    if not c.assistant.tasks and not (self._state.get("heliumSaved") and self._state.get("googleBusy")):
                        self._awaiting_route_for_tasks = True
                else:
                    self.poll()
            else:
                self._awaiting_route_for_tasks = False
                self.poll()

    @Slot(bool, result=bool)
    def setAskOnly(self, enabled):
        if self._offline or not self._state["commandsSupported"]:
            return False
        changed = self.system.commands.set_ask_only(enabled)
        self._publish(commandError="" if changed else "Finish the current request and enable Autonomous tasks first.")
        self.poll()
        return changed

    @Slot(bool)
    def setDesktopTasks(self, enabled):
        if not self._state["commandsSupported"]:
            return
        c = self.system.commands
        if isinstance(enabled, bool):
            self._user_disabled_tasks = not enabled
            if not enabled:
                self._awaiting_route_for_tasks = False
        with c.lock:
            if not enabled:
                c.cancel()
            restoring = self._state["heliumSaved"] and self._state["googleBusy"]
            if hasattr(c, "effective_agent_route"):
                resolved_route = c.effective_agent_route(force=True)
                provider_ok = bool(resolved_route) and (
                    not restoring or resolved_route != "antigravity_sub" or bool(c.planner)
                )
            else:
                provider = getattr(c, "task_provider", "") or ""
                if provider == "openai":
                    provider_ok = self._openai_tasks_ready(force=True)
                elif provider == "helium":
                    provider_ok = bool(c.planner) and not restoring
                elif provider == "gemini":
                    provider_ok = bool(c.decision.enabled)
                else:
                    provider_ok = (not restoring) and bool(
                        c.planner or c.decision.enabled or self._openai_tasks_ready(force=True)
                    )
            c.assistant.tasks = bool(enabled and c.assistant.enabled and c.actions
                                     and not c.busy() and provider_ok)
        if c.assistant.tasks:
            self._awaiting_route_for_tasks = False
            self._apply_persisted_gemini_scope(c)
        if not self._offline and isinstance(enabled, bool):
            try:
                self._persist({"assistant_autonomous_tasks": enabled})
                self._publish(assistantAutonomousTasks=enabled)
            except ValueError:
                pass
        self.poll()

    @Slot(bool)
    def shareAssistantScreen(self, enabled):
        if not self._state["commandsSupported"]:
            return
        self.setGeminiScope("window" if enabled else "text")

    @Slot(str, result=bool)
    def setGeminiScope(self, scope):
        if not self._state["commandsSupported"]:
            return False
        norm = "desktop" if str(scope or "").strip().lower() == "all" else str(scope or "").strip().lower()
        changed = self.system.commands.set_gemini_scope(norm)
        if changed:
            self._user_selected_text_scope = (norm == "text")
            if not self._offline and norm in ("text", "window", "desktop"):
                try:
                    self._persist({"assistant_gemini_scope": norm})
                    self._publish(assistantGeminiScope=norm)
                except ValueError:
                    pass
        self.poll()
        return changed

    def _read_decision(self, *, activate):
        # Read once for the saved indicator. Only explicit command activation
        # restores the secret into the selector, always without label sharing.
        try:
            from utils.command_ai import CAPS
            saved = credential_store.load_decision()
            if saved and saved[1] not in CAPS:
                raise credential_store.CredentialStorageError("Invalid saved limit.")
            self._publish(decisionSaved=bool(saved), decisionCap=saved[1] if saved else 1,
                          decisionVaultError=False, decisionStatus="")
            if activate and saved:
                self.system.commands.set_decision(*saved, False)
                self._publish(decisionStatus="Using your saved key.")
        except credential_store.CredentialStorageError:
            self._publish(decisionSaved=False, decisionVaultError=True,
                          decisionStatus="Cannot read Windows Credential Manager. Retry or forget the saved key.")
        except (Unavailable, ValueError) as error:
            self._publish(decisionStatus=str(error))

    @Slot(str, int, bool, bool, result=bool)
    def configureDecision(self, key, cap, labels, remember):
        if not self._state["commandsSupported"] or self._state["decisionVaultError"]:
            return False
        try:
            commands = self.system.commands
            if self._state["decisionSaved"] and not commands.decision.enabled:
                self._read_decision(activate=True)
                self.poll()
                return commands.decision.enabled
            if commands.decision.enabled:
                key = None
                remember = self._state["decisionSaved"]
            elif not key.strip():
                return False
            commands.set_decision(key, cap, labels, remember=remember)
            self._publish(decisionSaved=remember, decisionCap=cap if remember else 1,
                          decisionStatus=("Saved in Windows Credential Manager." if remember else
                                          "Enabled for this session only."))
        except credential_store.CredentialStorageError:
            self._publish(decisionStatus="Could not save to Windows Credential Manager. No changes applied.")
            return False
        except (Unavailable, ValueError) as error:
            self._publish(decisionStatus=str(error))
            return False
        self.poll()
        return True

    @Slot()
    def forgetDecision(self):
        if not self._state["commandsSupported"]:
            return
        self.system.commands.set_decision("", 1, False)
        try:
            if self._state["decisionSaved"] or self._state["decisionVaultError"]:
                credential_store.delete_decision()
            self._publish(decisionSaved=False, decisionVaultError=False, decisionCap=1,
                          decisionStatus="Key removed. Decision 2 is off.")
        except credential_store.CredentialStorageError:
            self._publish(decisionSaved=False, decisionVaultError=True,
                          decisionStatus="Decision 2 is off. The key may still be saved. Retry Forget key.")
        self.poll()

    @Slot()
    def retryDecision(self):
        if self._state["commandsSupported"] and self._state["decisionVaultError"]:
            self._read_decision(activate=False)

    def _resume_helium(self):
        # The previous worker may still be leaving its session. Defer until
        # idle so restoring the planner never interrupts an active command.
        self._resume_planner = False
        if not self._saved_planner or not self.system.commands.enabled or self._state["googleBusy"]:
            return
        self.rescanGoogle()
        path = self._state["cliPath"]
        if not path:
            self._publish(googleStatus="Helium is saved. Install the CLI or select Rescan.")
        elif path != self._saved_planner:
            self._publish(googleStatus="CLI location changed. Disable Helium and enable it again for this installation.")
        else:
            # Silent status check only. Never install or open a browser here.
            self._start_google()

    def _commands_has_active_work(self) -> bool:
        commands = getattr(self.system, "commands", None)
        if commands is None or not commands.busy():
            return False
        passive_fn = getattr(commands, "_is_passive_listening_only", None)
        return not (callable(passive_fn) and passive_fn())

    @Slot()
    def rescanGoogle(self):
        from utils.command_planner import executable
        if not self._state["commandsSupported"] or self._state["googleBusy"] or self._commands_has_active_work():
            return
        path = executable()
        if path != self._state["cliPath"]:
            self._planner_binary = ""
            self.system.commands.set_planner("")
            self._publish(cliPath=path, googleReady=False,
                          googleStatus="Check the new path, then check login." if path else "CLI not found.")
            self.poll()

    @Slot()
    def setupGoogle(self):
        self._start_google(setup=True)

    @Slot(bool)
    def googleLogin(self, interactive):
        self._start_google(interactive=interactive)

    @Slot(int, str)
    def _google_status(self, generation, message):
        if generation == self._generation["google"] and self._state["googleBusy"]:
            self._publish(googleStatus=message)

    def _start_google(self, *, setup=False, interactive=False):
        from utils import antigravity_setup
        if (self._closed or not self._state["commandsSupported"]
                or self._state["googleBusy"] or self._commands_has_active_work()):
            return
        previous = self._state["cliPath"]
        self.rescanGoogle()
        path = self._state["cliPath"]
        if not setup and (not path or previous != path):
            return
        self._planner_binary = ""
        self.system.commands.set_planner("")
        self._generation["google"] += 1
        generation = self._generation["google"]
        self._publish(googleBusy=True, googleReady=False,
                      googleStatus="Preparing Google sign-in…" if path else "Downloading Antigravity CLI…")
        self.poll()

        def report(message):
            if self._closed:
                raise Unavailable("Setup cancelled.")
            self._googleProgress.emit(generation, message)

        def work():
            try:
                binary = antigravity_setup.connect(path, setup=setup, interactive=interactive, report=report)
                return binary, ""
            except antigravity_setup.SetupError as exc:
                return "", str(exc)

        self._run_job("google", generation, work)

    @Slot(bool)
    def enablePlanner(self, enable):
        if not self._state["commandsSupported"] or self._closed:
            return
        commands = self.system.commands
        binary = self._planner_binary if enable else ""
        try:
            from utils.command_planner import executable
            if commands.busy() or (enable and self._state["googleBusy"]):
                raise Unavailable("Finish the current request or sign-in first.")
            if enable and (not binary or not self._state["googleReady"] or binary != executable()):
                raise Unavailable("Check your Google sign-in first.")
            # Saving an already verified path while Commands is off grants no
            # microphone, screen or input access. Startup rechecks the path and login.
            previous = commands.planner
            active_path = binary if commands.enabled else ""
            if previous != active_path:
                commands.set_planner(active_path)
            try:
                self._persist({"helium_cli_path": binary})
            except ValueError:
                if previous != active_path:
                    commands.set_planner(previous)
                self._publish(googleStatus="Could not save the Helium preference. Check access to settings and retry.")
                return
            self._saved_planner = binary
            self._resume_planner = False
            if active_path:
                status = "Helium is enabled. Choose Helium under Controls to use it for tasks."
            elif enable:
                status = "Helium saved. Start assistant or Commands to reconnect and use it."
            else:
                status = "Helium is off. It will stay off after restart."
            self._publish(heliumSaved=bool(binary), googleStatus=status)
        except Unavailable as error:
            self._publish(googleStatus=str(error))
        finally:
            self.poll()

    @Slot(str)
    def googleHelp(self, page):
        if self._offline:
            return
        urls = {"key": "https://aistudio.google.com/apikey", "credits": "https://me.developers.google.com/benefits",
                "cli": "https://antigravity.google/docs/getting-started/?tab=cli"}
        if page in urls:
            webbrowser.open(urls[page])

    @Slot()
    def stopCommand(self):
        if self._state["commandsSupported"]:
            self.system.commands.cancel()
            self.poll()

    @Slot(str)
    def selectGuide(self, mode):
        if mode not in {"hold", "hands_free", "live"}:
            return
        self._guide_mode = mode
        lesson = build_lesson(mode, self._state["primaryKeyId"], self._state["secondaryKeyId"], windows=self._state["liveSupported"], live_enabled=self._state["liveEnabled"])
        self._publish(guideLesson={
            "mode": lesson.mode, "title": lesson.title, "summary": lesson.summary,
            "shortcut": lesson.shortcut, "safety": lesson.safety, "availability": lesson.availability,
            "steps": [{"title": s.title, "detail": s.detail, "keys_down": sorted(s.keys_down),
                       "state": s.state, "text": s.text, "duration_ms": s.duration_ms} for s in lesson.steps],
        })

    def _persist(self, values):
        with config_paths.settings_lock:
            previous = {key: config_paths.settings.get(key) for key in values}
            config_paths.settings.update(values)
            if not config_paths.save_settings():
                config_paths.settings.update(previous)
                raise ValueError("Could not save preferences. Previous values were restored.")

    @Slot("QVariantMap")
    def savePreferences(self, values):
        if self._offline:
            return
        values = dict(values)
        try:
            changes = {}
            for field, setting in (("reducedMotion", "reduced_motion"), ("overlayEnabled", "overlay_enabled"),
                                   ("audioCuesEnabled", "audio_cues_enabled"), ("microphoneDbfs", "microphone_level_dbfs"),
                                   ("showWhatsNew", "show_whats_new_on_update")):
                if field in values:
                    if not isinstance(values[field], bool):
                        raise ValueError("Preference values must be true or false.")
                    changes[setting] = values[field]
            if "audioCueVolume" in values:
                volume = float(values["audioCueVolume"])
                if not math.isfinite(volume):
                    raise ValueError("Choose an audio volume between 0 and 100.")
                changes["audio_cue_volume"] = max(0, min(100, round(volume)))
            if values.get("liveEnabled") is False:
                changes["dictation_live_enabled"] = False
            if changes:
                self._persist(changes)
            if "primaryKey" in values or "secondaryKey" in values or "primaryKeyId" in values or "secondaryKeyId" in values:
                ids = {label: key for key, label in KEY_LABELS.items()}
                primary = values.get("primaryKeyId", values.get("primaryKey", self._state["primaryKeyId"]))
                secondary = values.get("secondaryKeyId", values.get("secondaryKey", self._state["secondaryKeyId"]))
                self.system.configure_dictation_keys(ids.get(primary, primary), ids.get(secondary, secondary))
            if "microphone" in values:
                self._save_microphone(values["microphone"])
            self._read_preferences()
            self.selectGuide(self._guide_mode)
            self._status("Preferences saved.")
            if values.get("liveEnabled") is True and not self._state["liveEnabled"]:
                if not self._state["liveSupported"]:
                    raise ValueError("Live Dictation currently requires Windows physical-input safeguards.")
                self._ask("enableLive", "Enable Live Dictation?", LIVE_NOTICE, self._enable_live)
        except (ValueError, TypeError, OverflowError) as exc:
            self._status(str(exc))
            self._read_preferences()

    def _enable_live(self):
        self._persist({"dictation_live_enabled": True})
        self._read_preferences()
        self.selectGuide(self._guide_mode)
        self._status("Live Dictation enabled.")

    @Slot("QVariantMap")
    def saveBackend(self, values):
        if self._offline:
            return
        values = dict(values)
        current = get_backend_config()
        try:
            if values.get("rememberOpenaiKey") and "openaiApiKey" in values and not secure_storage_available():
                raise ValueError("Secure credential storage is unavailable. Leave Remember key off to use a session key.")
            saved = save_backend_config(
                backend=values.get("backend", current.backend), api_url=values.get("apiUrl", current.api_url),
                api_token=values.get("apiToken", current.api_token),
                feedback_capture_method=values.get("feedbackCaptureMethod", current.feedback_capture_method),
                allowed_output_languages=values.get("outputLanguages", current.allowed_output_languages),
                provider_strategy=values.get("providerStrategy", current.provider_strategy),
                gpu_cleanup_enabled=values.get("gpuCleanupEnabled", current.gpu_cleanup_enabled),
                gpu_cleanup_preserve_formatting=values.get("gpuCleanupPreserveFormatting", current.gpu_cleanup_preserve_formatting),
            )
            self._invalidate_config()
            if "openaiApiKey" in values:
                persist_openai_api_key(values["openaiApiKey"], remember=values.get("rememberOpenaiKey") is True)
            active = get_runtime_backend_config()
            restart = replace(saved, gpu_cleanup_preserve_formatting=active.gpu_cleanup_preserve_formatting) != active
            self._read_backend()
            self._status("Settings saved. Restart CtrlSpeak to apply the backend changes." if restart else "Settings saved. Formatting preference applies immediately.")
        except Exception:
            # Do not echo validation/transport exception text: URLs and secrets
            # may be embedded in third-party exception messages.
            self._status("Backend settings could not be fully saved. Check the URL, languages, credentials, and configuration folder permissions.")
            self._read_backend()

    def _invalidate_config(self):
        self._config_epoch += 1
        self._generation["capabilities"] += 1
        self._generation["corrections"] += 1
        self._mutation_queue.clear()
        self._mutation_errors.clear()
        self._capabilities = {}
        self._confirmation = None
        self._publish(providerProfiles=[], routeOrder=[], corrections=[], correctionsBusy=False,
                      correctionsStatus="Settings changed. Refresh to load this gateway's rules.",
                      capabilitiesStatus="Settings changed. Refresh to read gateway capabilities.")

    def _ask(self, action, title, message, callback):
        self._confirmation = (action, callback, self._config_epoch)
        self._publish(confirmationTitle=title, confirmationMessage=message)
        self.requestAction.emit("confirm:" + action)

    @Slot(str)
    def confirmAction(self, action):
        pending, self._confirmation = self._confirmation, None
        self._publish(confirmationTitle="", confirmationMessage="")
        if not pending or pending[0] != action or pending[2] != self._config_epoch or self._closed:
            return
        try:
            pending[1]()
        except Exception:
            self._status("The requested operation could not complete. Check CtrlSpeak's status and try again.")

    @Slot()
    def cancelConfirmation(self):
        self._confirmation = None
        self._publish(confirmationTitle="", confirmationMessage="")

    @Slot(str)
    def action(self, action):
        if self._closed:
            return
        navigation = {"hide", "quit", "openCapture", "openRouting", "openCorrections", "openUpdates", "openSystem", "openTranscription", "openCommands", "openKeyPhrases"}
        if self._offline and action not in navigation and not action.startswith("guide:"):
            return
        if self._update_handoff_pending and action in {
            "startHandsFree", "startLive", "retryFailed", "startClient", "stopClient",
            "checkUpdates", "downloadUpdate", "installUpdate", "cancelUpdate",
            "downloadModel", "installCuda",
        }:
            return
        controls = {"mute": "toggle_dictation_mute", "finish": "finish_dictation_mode",
                    "cancel": "cancel_active_transcription", "copyPending": "copy_pending_dictation",
                    "discardPending": "discard_pending_dictation", "copyLast": "copy_last_transcript_from_tray",
                    "retryFailed": "request_retry_failed_recording", "discardFailed": "discard_failed_recording"}
        if action in controls:
            getattr(self.system, controls[action])()
            self.poll()
        elif action.startswith("guide:"):
            self.selectGuide(action.partition(":")[2])
        elif action in navigation | {"startHandsFree", "startLive", "openLogs", "startClient", "stopClient", "refreshServers"}:
            self.requestAction.emit(action)
        elif action == "openAgentBar":
            self.openAgentBar()
        elif action == "refreshMicrophones":
            self.refreshMicrophones()
        elif action == "refreshCapabilities":
            self.refreshCapabilities()
        elif action == "refreshCorrections":
            self.refreshCorrections()
        elif action == "refreshSystem":
            self.refreshSystem()
        elif action == "checkUpdates" and not self._offline:
            self._coordinator.check_async()
        elif action == "cancelUpdate":
            self._coordinator.cancel()
        elif action == "downloadUpdate":
            self._request_download()
        elif action == "installUpdate":
            self._request_install()
        elif action == "viewRelease" and self._update_event.release:
            webbrowser.open_new_tab(self._update_event.release.release_url)
        elif action == "copyUpdateDiagnostics":
            from PySide6.QtGui import QGuiApplication
            event = self._update_event
            QGuiApplication.clipboard().setText("\n".join((f"CtrlSpeak {APP_VERSION}", f"Runtime: {self._update_runtime}", f"State: {event.state}", f"Code: {event.error_code or 'none'}", f"Target: {event.release.version if event.release else 'none'}", f"Downloaded bytes: {event.downloaded}/{event.total}")))
        elif action == "forgetOpenaiKey":
            self._ask(action, "Forget OpenAI API key?", "Remove the saved OpenAI key from this computer and from the running session?", self._forget_key)
        elif action == "clearGatewayToken":
            self._ask(action, "Clear gateway token?", "Remove the saved gateway token? This may prevent access to an authenticated gateway after restart.", lambda: self.saveBackend({"apiToken": ""}))
        elif action == "downloadModel":
            self.saveSystem({"downloadModel": self._state["model"]})
        elif action == "installCuda":
            if not self._state.get("cudaInstallSupported"):
                self.refreshSystem()
            else:
                self._ask(action, "Prepare CUDA runtime?", "Download the CUDA runtime required by CtrlSpeak on this Windows computer?", self._install_cuda)

    def _forget_key(self):
        forget_openai_api_key()
        commands = getattr(self.system, "commands", None)
        if commands is not None and hasattr(commands, "lock"):
            with commands.lock:
                if getattr(commands, "task_provider", "") == "openai" and commands.assistant.tasks:
                    commands.cancel()
                    commands.assistant.tasks = False
                if hasattr(commands, "_openai_ready_checked"):
                    commands._openai_ready_checked = 0.0
        self._read_backend()
        self.poll()
        self._status("OpenAI key removed from this computer and the current session.")

    def _run_job(self, kind, generation, work, *, epoch=None):
        signal = self._jobFinished
        def run():
            try:
                value, error = work(), False
            except Exception:
                value, error = None, True
            try:
                signal.emit((kind, generation, epoch, value, error))
            except RuntimeError:
                # The application may already have destroyed its Qt owner.
                pass
        try:
            threading.Thread(target=run, name="CtrlSpeakQt-" + kind, daemon=True).start()
        except Exception:
            signal.emit((kind, generation, epoch, None, True))

    @Slot(object)
    def _finish_job(self, result):
        kind, generation, epoch, value, error = result
        if kind == "updateHandoff":
            # A detached helper is already waiting for this process to exit.
            # Never discard a successful launch because a backend, page, or
            # coordinator generation changed while verified files were copied.
            self._update_handoff_pending = False
            if not error:
                self.requestAction.emit("updateShutdown")
            else:
                self.system.end_update_handoff()
                if not self._closed:
                    self._apply_update(self._update_event)
                    self._publish(updateStatus="The updater could not be prepared. Your installed version is unchanged. Retry or inspect the CtrlSpeak logs.")
                    self.poll()
            return
        if self._closed:
            return
        if kind == "mutation":
            self._mutation_running = False
            if epoch == self._config_epoch:
                if error:
                    self._mutation_errors.append("A correction change failed. Check access and try again.")
                self._publish(correctionsStatus=" · ".join(self._mutation_errors) if error else "Correction saved.")
            self._start_mutation()
            if not self._mutation_running and not self._mutation_queue and epoch == self._config_epoch:
                self.refreshCorrections()
            return
        if generation != self._generation[kind] or (epoch is not None and epoch != self._config_epoch):
            return
        if kind == "google":
            from utils.command_planner import executable
            current = executable()
            binary, message = value if not error else ("", "Could not verify Google sign-in. Retry setup or use Installation help.")
            if binary and binary != current:
                binary, message = "", "CLI location changed. Check the path and run setup again."
            self._planner_binary = binary
            if binary and self._saved_planner:
                if binary != self._saved_planner:
                    message = "CLI location changed. Disable Helium and enable it again for this installation."
                elif self.system.commands.enabled:
                    if self._commands_has_active_work():
                        self._resume_planner = True
                        message = "Helium will reconnect after the current command."
                    else:
                        try:
                            self.system.commands.set_planner(binary)
                            message = "Helium reconnected with your saved preference."
                        except Unavailable as exc:
                            message = str(exc)
                else:
                    message = "Signed in. Helium will reconnect when you start Assistant or Commands."
            self._publish(cliPath=current, googleBusy=False, googleReady=bool(binary),
                          googleStatus=message or "Signed in. Check your account and quota before enabling Helium.")
            self.poll()
            return
        if kind in {"capabilities", "corrections"} and value is not None:
            current = get_runtime_backend_config() if kind == "corrections" else get_backend_config()
            if value[0] != current:
                return
        if kind == "microphones":
            if error:
                self._publish(microphoneStatus="Microphones could not be read. Check the operating system audio settings.")
                return
            self._microphones = {DEFAULT_MICROPHONE: None}
            for name, label in value:
                self._microphones[str(label or name)] = name
            preferred = self.system.get_input_device_preference()
            selected = next((label for label, name in self._microphones.items() if name == preferred), DEFAULT_MICROPHONE)
            self._publish(microphones=list(self._microphones), microphone=selected,
                          microphoneStatus="Preferred microphone unavailable; system default will be used." if preferred and selected == DEFAULT_MICROPHONE else "Microphone preference is ready.")
        elif kind == "capabilities":
            if error:
                self._capabilities = {}
                self._publish(providerProfiles=[], routeOrder=[], capabilitiesStatus="Gateway unavailable. Check the URL, network link, and token.")
                return
            _config, payload, rtt = value
            self._capabilities = payload
            order = _route_order(_config.provider_strategy, payload)
            profiles = providers_from_capabilities(payload)
            cards = []
            for p in profiles:
                provider_id = _canonical_provider(p.provider_id)
                cards.append({"id": provider_id, "label": p.display_name, "model": p.model_name or "", "device": p.device or "",
                              "stateLabel": p.state_label, "probeLabel": "Worker probe " + format_latency_ms(p.probe_duration_ms) if p.probe_duration_ms is not None else "Gateway RTT " + format_latency_ms(rtt),
                              "detail": "Availability is verified by a request." if provider_id == "openai-gpt-transcribe" else "Advertised by the authenticated gateway.",
                              "lastRequestLabel": "No request in this session", "order": order.index(provider_id) + 1 if provider_id in order else 0})
            choices = [{"id": "server-default", "label": STRATEGIES["server-default"]}]
            for raw in payload.get("strategies", []):
                if isinstance(raw, dict) and isinstance(raw.get("id"), str) and raw["id"] in STRATEGIES and raw["id"] != "server-default":
                    choices.append({"id": raw["id"], "label": STRATEGIES[raw["id"]]})
            self._publish(providerProfiles=cards, strategyChoices=choices, routeOrder=order,
                          capabilitiesStatus=f"Authenticated gateway responded · RTT {format_latency_ms(rtt)}")
        elif kind == "corrections":
            self._publish(correctionsBusy=False)
            if error:
                self._publish(correctionsStatus="Corrections unavailable. Check Remote API access and try again.")
            else:
                rules = [{key: rule.get(key) for key in ("id", "source_phrase", "replacement_phrase", "scope", "enabled", "priority")} for rule in value[1]]
                suffix = " · " + " · ".join(self._mutation_errors) if self._mutation_errors else ""
                self._publish(corrections=rules, correctionsStatus=f"{len(rules)} visible correction rules · active runtime gateway{suffix}")
                self._mutation_errors.clear()
        elif kind == "system":
            self._publish(systemBusy=False)
            if error:
                self._publish(systemStatus="System operation did not complete. Check local model/runtime availability and try again.")
            else:
                self._publish(**value)

    @Slot()
    def refreshMicrophones(self):
        if self._offline:
            return
        self._generation["microphones"] += 1
        self._publish(microphoneStatus="Reading microphones…")
        self._run_job("microphones", self._generation["microphones"], self.system.list_input_audio_devices)

    def _save_microphone(self, label):
        if label not in self._microphones:
            raise ValueError("Refresh microphones and choose an available input device.")
        # The runtime reads this exact setting at capture time. Persist here so
        # a disk failure can restore the old value before reporting success.
        self._persist({"input_device": self._microphones[label]})
        self._publish(microphone=label, microphoneStatus="Microphone preference saved.")

    @Slot()
    def refreshCapabilities(self):
        if self._offline:
            return
        self._generation["capabilities"] += 1
        config = get_backend_config()
        if config.backend != "api":
            self._capabilities = {}
            self._publish(providerProfiles=[], routeOrder=[], capabilitiesStatus="Embedded backend selected. Gateway telemetry is inactive.")
            return
        self._publish(capabilitiesStatus="Reading authenticated gateway capabilities…")
        factory = self._client_factory
        def work():
            started = time.monotonic()
            payload = factory(config, timeout_seconds=10).get_capabilities()
            return config, payload, (time.monotonic() - started) * 1000
        self._run_job("capabilities", self._generation["capabilities"], work, epoch=self._config_epoch)

    @Slot()
    def refreshCorrections(self):
        if self._offline:
            return
        if self._mutation_running or self._mutation_queue:
            return
        self._generation["corrections"] += 1
        config = get_runtime_backend_config()
        if config.backend != "api":
            self._publish(corrections=[], correctionsBusy=False, correctionsStatus="Corrections require the active Remote API backend. Restart to apply saved backend changes.")
            return
        self._publish(correctionsBusy=True, correctionsStatus="Loading correction rules…")
        factory = self._client_factory
        self._run_job("corrections", self._generation["corrections"], lambda: (config, factory(config, timeout_seconds=20).list_corrections()), epoch=self._config_epoch)

    @Slot(str, "QVariantMap")
    def correction(self, operation, values):
        if self._offline:
            return
        values = dict(values)
        if get_runtime_backend_config().backend != "api":
            self._publish(correctionsStatus="Corrections require the active Remote API backend. Restart to apply saved backend changes.")
            return
        if operation not in {"add", "update", "delete"}:
            return
        if operation == "add" or any(key in values for key in ("source_phrase", "replacement_phrase")):
            source, replacement = str(values.get("source_phrase", "")).strip(), str(values.get("replacement_phrase", "")).strip()
            if not source or not replacement or source == replacement:
                self._publish(correctionsStatus="Enter two different, non-empty phrases.")
                return
            values.update(source_phrase=source, replacement_phrase=replacement)
        if operation != "add" and not any(str(r["id"]) == str(values.get("id")) for r in self._state["corrections"]):
            self._publish(correctionsStatus="Refresh and select a correction rule first.")
            return
        callback = lambda: self._enqueue_mutation(operation, values)
        if operation == "delete":
            self._ask("deleteCorrection", "Delete correction?", "Delete the selected correction rule from the active runtime gateway?", callback)
        elif operation == "add" and values.get("scope") == "global":
            self._ask("globalCorrection", "Create a global correction?", "This rule will apply to every gateway user. Create it with global scope?", callback)
        else:
            callback()

    def _enqueue_mutation(self, operation, values):
        self._generation["corrections"] += 1
        self._mutation_queue.append((self._config_epoch, get_runtime_backend_config(), operation, dict(values)))
        self._publish(correctionsBusy=True, correctionsStatus="Saving correction changes…")
        self._start_mutation()

    def _start_mutation(self):
        if self._mutation_running or not self._mutation_queue:
            return
        epoch, config, operation, values = self._mutation_queue.popleft()
        if epoch != self._config_epoch:
            self._start_mutation()
            return
        self._mutation_running = True
        factory = self._client_factory
        def work():
            client = factory(config, timeout_seconds=20)
            if operation == "add":
                return client.create_correction(values["source_phrase"], values["replacement_phrase"], scope=values.get("scope", "user"))
            if operation == "delete":
                return client.delete_correction(str(values["id"]))
            changes = {key: values[key] for key in ("source_phrase", "replacement_phrase", "enabled") if key in values}
            return client.update_correction(str(values["id"]), **changes)
        self._run_job("mutation", 0, work, epoch=epoch)

    @Slot(object)
    def _apply_update(self, event):
        if self._closed or event.generation < self._update_event.generation:
            return
        self._update_event = event
        busy = self._update_handoff_pending or event.state in {"checking", "downloading", "applying_patch", "falling_back", "verifying", "launching_updater"}
        writable = self._update_runtime == "packaged_user_writable"
        status = event.message
        if self._update_runtime == "source_checkout":
            status += " Source checkouts are updated through Git; binary installation is disabled."
        if self._update_runtime == "packaged_manual_install_required":
            status += " This installation requires a manual update."
        if self._update_handoff_pending:
            status = "Preparing the verified update. CtrlSpeak will restart when the external updater is ready."
        release = event.release
        # A previous transfer cannot change in this process while downloading.
        # Opening the active journal can block a Windows rename from the worker.
        transfer = self._state.get("updateTransfer", "")
        if not busy and not self._offline:
            receipt = latest_completed_transfer()
            transfer = (f"Previous transfer: {receipt.get('transfer_mode', 'full')} · "
                        f"{receipt.get('download_bytes', 0)} bytes" if receipt else "")
        self._publish(updateState="launching_updater" if self._update_handoff_pending else event.state, updateStatus=status, updateBusy=busy,
                      updateProgress=round(min(100., 100. * event.downloaded / event.total), 1) if event.total else 0.,
                      updateCanCheck=not busy, updateCanCancel=not self._update_handoff_pending and event.state in {"downloading", "applying_patch", "falling_back"},
                      updateCanDownload=bool(not busy and writable and release and event.state in {"available", "failed"}),
                      updateCanInstall=bool(not busy and writable and event.state == "ready_to_install" and release and event.transaction),
                      updateReleaseAvailable=bool(release), updateRuntime=self._update_runtime,
                      updateVersion=str(release.version) if release else "", updateNotes=sanitize_release_notes(release.notes) if release else "",
                      updateTransfer=transfer)
        if not self._offline and event.state in {"up_to_date", "available", "newer_than_release", "manual_install_required"} and event.generation != self._last_check_generation:
            self._last_check_generation = event.generation
            try:
                checked = utc_now_iso()
                self._persist({"last_update_check_at": checked})
                self._publish(updateLastCheck=checked)
            except ValueError:
                self._publish(updateStatus=status + " The check time could not be saved.")

    def _request_download(self):
        event = self._update_event
        if not self._state.get("updateCanDownload") or not event.release:
            self._status("A verified update in a writable packaged installation is required.")
            return
        generation, release = event.generation, event.release
        def download():
            if self._update_event.generation == generation and self._update_event.release == release:
                self._coordinator.download_async(installation_path=Path(sys.executable))
        description = f"{release.transfer_description}: {release.download_size / (1024 * 1024):.1f} MB"
        self._ask("downloadUpdate", "Download verified update?", f"Update CtrlSpeak {APP_VERSION} to {release.version}.\n{description}\nSettings and models are retained. A full download is used if a delta cannot be applied.", download)

    def _request_install(self):
        event = self._update_event
        if not self._state.get("updateCanInstall") or not event.transaction:
            return
        if self.system.is_transcription_busy():
            self._status("Finish or cancel the current transcription before restarting to update.")
            return
        generation, transaction = event.generation, event.transaction
        def install():
            from utils.update_helper import prepare_update_handoff
            if self._update_handoff_pending or self._update_event.generation != generation or self._update_event.transaction != transaction or self.system.is_transcription_busy():
                return
            if not self.system.begin_update_handoff():
                self._status("Finish or cancel the current transcription before restarting to update.")
                return
            self._update_handoff_pending = True
            self._apply_update(self._update_event)
            self.poll()
            self._run_job("updateHandoff", generation, lambda: prepare_update_handoff(transaction))

        self._ask("installUpdate", "Restart and install?", "CtrlSpeak will close, apply the verified update, and restart. The updater can restore the previous executable if startup verification fails.", install)

    @staticmethod
    def _system_snapshot():
        from utils import models
        from utils.cuda_probe import automatic_runtime_install_supported
        name = models.get_current_model_name()
        supported = models.cuda_driver_available()
        ready = supported and models.cuda_runtime_ready(ignore_preference=True, quiet=True)
        return dict(device=models.get_device_preference(), model=name,
                    modelStatus=f"{name}: {'available locally' if models.model_files_present(models.model_store_path_for(name)) else 'not downloaded'}.",
                    cudaSupported=supported, cudaInstallSupported=supported and automatic_runtime_install_supported(),
                    cudaStatus="CUDA runtime is ready." if ready else "CUDA runtime is not ready." if supported else "No compatible NVIDIA GPU detected.",
                    systemStatus="Local runtime status refreshed.")

    @Slot()
    def refreshSystem(self):
        if self._offline or self._state.get("systemBusy"):
            return
        self._generation["system"] += 1
        self._publish(systemBusy=True)
        self._run_job("system", self._generation["system"], self._system_snapshot)

    @Slot("QVariantMap")
    def saveSystem(self, values):
        if self._offline or self._update_handoff_pending:
            return
        values = dict(values)
        if "microphone" in values:
            try:
                self._save_microphone(values["microphone"])
            except Exception:
                self._status("Microphone preference could not be saved. Refresh devices and try again.")
        if self._state.get("systemBusy"):
            return
        if "downloadModel" in values:
            name = values["downloadModel"]
            if name not in {"small", "large-v3"}:
                return
            self._ask("downloadModel", "Download local model?", f"Download the {name} speech model from Hugging Face into CtrlSpeak's model folder? This can be a large download.", lambda: self._download_model(name))
        elif "model" in values or "device" in values:
            name, device = values.get("model"), values.get("device")
            if name is not None and name not in {"small", "large-v3"}:
                self._status("Choose the small or large-v3 model.")
                return
            if device is not None and device not in {"cpu", "cuda"}:
                self._status("Choose CPU or CUDA.")
                return
            self._run_system_change(model=name, device=device)

    def _run_system_change(self, *, model=None, device=None):
        if self._offline or self._state.get("systemBusy") or self.system.is_transcription_busy():
            self._status("Finish the current operation before changing the local runtime.")
            return
        self._generation["system"] += 1
        self._publish(systemBusy=True, systemStatus="Preparing local runtime…")
        def work():
            from utils import models
            if model:
                if not models.model_files_present(models.model_store_path_for(model)):
                    return dict(systemStatus="Download this model before activating it.")
                models.set_current_model_name(model)
            if device:
                if device == "cuda" and not models.cuda_runtime_ready(ignore_preference=True, quiet=True):
                    return dict(systemStatus="CUDA is not ready. Prepare the runtime before switching to GPU.")
                models.set_device_preference(device)
            if model or device:
                models.unload_transcriber()
                if models.initialize_transcriber(force=True, allow_client=True, interactive=False) is None:
                    raise ValueError("Model initialization failed")
            result = AuroraBridge._system_snapshot()
            result["systemStatus"] = "Local runtime updated."
            return result
        self._run_job("system", self._generation["system"], work)

    def _install_cuda(self):
        if self._offline or self._state.get("systemBusy") or self.system.is_transcription_busy():
            return
        from utils import models
        from utils.cuda_probe import automatic_runtime_install_supported
        if not automatic_runtime_install_supported() or not models.cuda_driver_available():
            self._status("Automatic CUDA installation is unavailable on this system. See the build guide for Linux prerequisites.")
            return
        if not models.ensure_cuda_runtime_from_existing():
            models.download_cuda_runtime_with_gui()
        self.refreshSystem()

    def _download_model(self, name):
        if self._offline or self._state.get("systemBusy") or self.system.is_transcription_busy():
            return
        from utils import models
        completed = models.download_model_with_gui(name, block_during_download=True)
        self._status("Model downloaded. Select Activate to use it." if completed else "Model download did not complete.")
        self.refreshSystem()

    @Slot()
    def refresh(self):
        self._read_preferences()
        self._read_backend()
        self.poll()

    @Slot()
    def stop(self):
        self.close()

    @Slot()
    def close(self):
        if self._closed:
            return
        self._timer.stop()
        self._closed = True
        self._confirmation = None
        self._mutation_queue.clear()
        self._coordinator.remove_listener(self._update_listener)
