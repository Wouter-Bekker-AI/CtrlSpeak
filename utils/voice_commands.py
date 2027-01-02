"""Single-flight, session-only push-to-command control, independent of dictation."""
from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
import os
from pathlib import Path
import json
import sys
import threading
import time

from utils import agent_log, agent_routing, command_planner, config_paths, credential_store, task_codex, task_gemini, task_openai
from utils.route_health import ProviderError, RouteHealthTracker, status_display_label
from utils.screen_assistant import ScreenAssistant
from utils.screen_privacy import scrub
from utils.spoken_reply import LocalReader
from utils import annotations as ann
from utils.guide_session import GUIDE_TTL, Guide
from utils.command_ai import Decision, safe_goal
from utils.command_intents import Intent, Unavailable, normalized, parse, recognize
from utils.config_paths import get_logger
from utils.command_workflows import Workflows, phrase, local_steps
from utils.version import APP_VERSION

log = get_logger()
_ORIG_RESOLVE_OPENAI_KEY = task_openai.resolve_openai_key
KEYS = ("f8", "f9", "f10")
TIMEOUT = 15.0
TASK_LIMIT = 30
CONVERSATION_TTL = 900.0
FOLLOWUP_SECONDS = 12
MAX_REPLY_CHARS = 1200
# A paused plan needs a reminder of attempted steps, never their payloads.
_CONTEXT_ACTIONS = frozenset(("click", "double", "move", "drag", "scroll", "point", "open", "window",
                              "press", "type", "wait", "inspect", "note", "focus", "select"))
_STOP_PHRASES = frozenset({
    "stop", "cancel", "pause", "stop that", "cancel that", "pause that",
    "abort", "never mind", "nevermind", "stop listening",
})


def _is_stop_phrase(text: str) -> bool:
    clean = " ".join("".join(ch if ch.isalnum() or ch.isspace() else " " for ch in str(text or "").casefold()).split())
    return clean in _STOP_PHRASES


def _paused_actions(steps):
    result = []
    for step in (steps or [])[-8:]:
        words = str(step.get("action") or "").casefold().split(maxsplit=1)
        if words and words[0] in _CONTEXT_ACTIONS:
            result.append({"action": words[0]})
    return result


@dataclass
class ConversationState:
    """In-memory only conversational continuity for say/reply/Pause-and-Steer."""
    provider: str = ""
    original_goal: str = ""
    turns: list = field(default_factory=list)
    pending_question: str = ""
    paused_goal: str = ""
    paused_steps: list = field(default_factory=list)
    last_reply: str = ""
    reply_kind: str = ""
    updated_at: float = 0.0

    def active(self) -> bool:
        return bool(self.turns or self.pending_question or self.paused_goal or self.last_reply)

    def persistent(self) -> bool:
        return self.reply_kind in ("question", "reply", "paused")

    def clear(self) -> None:
        self.provider = ""
        self.original_goal = ""
        self.turns.clear()
        self.pending_question = ""
        self.paused_goal = ""
        self.paused_steps.clear()
        self.last_reply = ""
        self.reply_kind = ""
        self.updated_at = 0.0


@dataclass
class Request:
    number: int
    started: float
    target: object
    stop: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    released: float = 0
    deadline: float = 0
    choices: tuple = ()
    window_task: object = None
    control_query: object = None
    follow_up: tuple = ()
    decision_error: str = ''
    task: object = None
    changing_window: bool = False
    delivered: tuple | None = None
    intent: object = None
    evidence: object = None
    route: str = ""
    steps: tuple = ()
    index: int = 0
    sent: int = 0
    confirmed: int = 0
    source: str = ""
    voice: bool = False
    timed_followup: bool = False
    speaking: bool = False
    answer_kind: str = ""
    guide: Guide | None = None
    refresh_hint: bool = False
    ask_only: bool = False


def same_context(before, after, action):
    if not action.endswith(" tab"):
        return before == after
    _, tabs, selected = before
    _, current_tabs, current = after
    delta = 1 if action == "next tab" else -1
    return tabs == current_tabs and len(tabs) >= 2 and current == tabs[(tabs.index(selected)+delta) % len(tabs)]


class Commands:
    def __init__(self, host, desktop, *, clock=time.monotonic):
        self.host, self.desktop, self.clock = host, desktop, clock
        self.lock = threading.RLock()
        self.workflows = Workflows()
        self.decision = Decision()
        self.assistant = ScreenAssistant(self)
        self.listen_after = self.level = 0.
        self.followup_until = 0.
        self.speaker = LocalReader(host, clock=clock)
        self.heard = self.task_detail = ''
        self.conversation = ConversationState()
        self.guide = None
        self.ask_only = False
        self.ask_notice = ""
        self.planner = ""
        self.codex_binary = ""
        self._agy_binary = ""
        self._codex_signed_in = False
        self._codex_detail = "Not checked"
        self._agy_signed_in = False
        self._agy_detail = "Not checked"
        self._cli_probe_in_flight = False
        self._cli_probed_once = False
        self._cli_last_probed_at = 0.0
        self._route_test_state = {
            rid: {"testing": False, "lastTestOk": False, "lastTestLabel": "", "lastTestMs": 0}
            for rid in agent_routing.ROUTE_IDS
        }
        self.agent_routing = agent_routing.default_agent_routing()
        self.route_health = RouteHealthTracker(clock=clock)
        self.fallback_notice = ""
        self.last_failover_reason = ""
        self.vision_notice = ""
        self._agent_keys_cache = {}
        self._free_tier_checked = 0.0
        self._free_tier_confirmed = False
        self.task_provider = ""
        self.task_model = task_openai.DEFAULT_OPENAI_TASK_MODEL
        self._openai_ready_cache = False
        self._openai_ready_checked = 0.0
        self.enabled = self.actions = self.read = False
        self.key = "f8"
        self.serial = 0
        self.request = None
        self.worker = None
        self.panel = None
        self.rect = None
        self.annotations = []
        self.annotations_until = 0.0
        self._anchors = ()
        self._anchor_ids = ()
        self._anchor_due = 0.
        self.batch_step = 0
        self.batch_total = 0
        self.batch_label = ""
        self.elevated_notice = ""
        self.phase, self.title, self.message = "idle", "Ready", ""
        self.until = 0
        self.history = deque(maxlen=8)
        self._recent_runs = deque(maxlen=15)
        self._last_task_report = ""
        self._prompt_history = deque(maxlen=20)
        self._last_user_prompt = ""
        self._resume_live_after_dictation = False
        self.approval_mode = "dangerous"
        self._queued_prompts = deque(maxlen=8)
        self._bg_listen_stop = threading.Event()
        self._bg_listen_thread = None
        self._bg_listening = False
        self.pointer_target = None
        self.pointer_kind = ""
        self.pointer_event_seq = 0

    def task_report(self):
        """Only serialized counters are eligible for the clipboard."""
        with self.lock:
            return self._last_task_report if self.enabled and not self.busy() else ""

    def diagnostic_bundle(self) -> str:
        """Return strictly content-free redacted diagnostic JSON (zero prompts, titles, paths, or keys)."""
        routing_snap = self.agent_routing_snapshot()
        with self.lock:
            last_run = json.loads(self._last_task_report) if self._last_task_report else {}
            recent = [dict(r) for r in self._recent_runs]
        payload = {
            "appVersion": APP_VERSION,
            "platform": sys.platform,
            "routingSummary": {
                "mode": routing_snap.get("mode", "auto"),
                "activeRoute": routing_snap.get("activeRoute", ""),
                "activeModel": routing_snap.get("activeModel", ""),
                "routes": [
                    {
                        "id": r.get("id", ""),
                        "tier": r.get("tier", ""),
                        "enabled": bool(r.get("enabled", False)),
                        "paidOptIn": bool(r.get("paidOptIn", False)),
                        "model": r.get("model", ""),
                        "hasCredential": bool(r.get("hasCredential", False)),
                        "status": r.get("status", ""),
                        "cooldownRemainingS": int(r.get("cooldownRemainingS", 0)),
                        "quotaRemainingPct": int(r.get("quotaRemainingPct", -1)),
                        "calls": int(r.get("calls", 0)),
                        "estimatedSpendUsd": float(r.get("estimatedSpendUsd", 0.0)),
                    }
                    for r in (routing_snap.get("routes") or ())
                ],
            },
            "lastRun": last_run,
            "recentRuns": recent,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def clear_activity(self):
        with self.lock:
            if self.busy():
                return False
            self.history.clear()
            self._recent_runs.clear()
            self._last_task_report = ""
            return True

    def busy(self):
        # Called from the host's transcription lock. No reverse lock acquisition.
        return self.request is not None or (self.worker is not None and self.worker.is_alive())

    def configure(self, enabled, actions, read, key):
        if key not in KEYS:
            raise ValueError("Select F8, F9 or F10.")
        with self.lock:
            if enabled and key in (self.host.settings.get("dictation_primary_key"),
                                   self.host.settings.get("dictation_secondary_key")):
                raise ValueError("Choose a different key from both dictation shortcuts.")
            self.cancel()
            self.enabled = enabled is True
            self.actions = self.enabled and actions is True
            self.read = self.enabled and read is True
            self.key = key
            self.phase, self.title, self.message = "idle", "Ready", ""
            self.rect = self.panel = None
            self.until = 0
            self.batch_step = 0
            self.batch_total = 0
            self.batch_label = ""
            self.elevated_notice = ""
            if not self.enabled:
                self._resume_live_after_dictation = False
                self._stop_bg_listener()
                self._queued_prompts.clear()
                self.pointer_target = None
                self.pointer_kind = ""
                self.ask_only = False
                self.ask_notice = ""
                self.vision_notice = ""
                self.assistant.off()
                self.history.clear()
                self._recent_runs.clear()
                self._last_task_report = ""
                self._prompt_history.clear()
                self._last_user_prompt = ""
                self.decision.configure("", 1, False)
                self.invalidate_route_key_cache("gemini_free")
                self.planner = ""
                self.conversation.clear()
                self.clear_annotations()

    def set_decision(self, key, cap, labels, *, remember=False):
        with self.lock:
            if key != "" and (not self.enabled or self.busy()):
                raise Unavailable("Enable Commands and finish any current request first.")
            self.cancel()
            if key == "":
                self.assistant.tasks = False
                self.assistant.vision = False
            self.decision.configure(key.strip() if key is not None else None, cap, labels,
                                    remember=remember)
            self.invalidate_route_key_cache("gemini_free")

    def _is_passive_listening_only(self) -> bool:
        if not (self.continuous_listening_enabled() and self.assistant.live and not self.followup_until):
            return False
        job = self.request
        if job is None:
            return True
        return self.phase == "listening" and getattr(job, "task", None) is None

    def set_planner(self, binary):
        with self.lock:
            passive_live = self._is_passive_listening_only()
            active_busy = self.busy() and not passive_live
            if binary and (not self.enabled or active_busy or binary != command_planner.executable()):
                raise Unavailable("Enable Commands and check your Google sign-in.")
            if not passive_live:
                self.cancel()
            self.planner = binary
            if not self.effective_agent_route(force=True):
                self.assistant.tasks = False

    def _has_agent_key(self, route_id: str, *, force: bool = False) -> bool:
        if route_id == "openai_paid":
            explicit = getattr(self, "openai_key", None)
            if isinstance(explicit, str) and explicit.strip():
                return True
        explicit_map = getattr(self, "agent_keys", None)
        if isinstance(explicit_map, dict) and str(explicit_map.get(route_id) or "").strip():
            return True
        with self.lock:
            now = time.monotonic()
            cached = self._agent_keys_cache.get(route_id)
            if not force and cached and now - cached[0] < 1.0:
                return cached[1]
            ready = credential_store.has_agent_api_key(route_id)
            self._agent_keys_cache[route_id] = (now, ready)
            return ready

    def invalidate_route_key_cache(self, route_id: str = "") -> None:
        with self.lock:
            self._agent_keys_cache.clear()
            self._free_tier_checked = 0.0
            self._openai_ready_checked = 0.0
            if route_id and not self._route_test_state[route_id]["testing"]:
                self.set_route_test_result(route_id, False, "")

    def _free_tier_ready(self):
        # Polling the UI must not read three credentials on every frame. The
        # request path checks the actual key and marker again before any POST.
        with self.lock:
            now = time.monotonic()
            if not self._free_tier_checked or now - self._free_tier_checked >= 1.0:
                self._free_tier_confirmed = credential_store.gemini_free_confirmed(task_gemini.active_free_key(self))
                self._free_tier_checked = now
            return self._free_tier_confirmed

    def confirm_gemini_free_tier(self, checked: bool) -> None:
        with self.lock:
            if self.busy() or self._route_test_state["gemini_free"]["testing"]:
                raise Unavailable("Finish the current request first.")
            credential_store.set_gemini_free_confirmation(task_gemini.active_free_key(self), checked)
            self.invalidate_route_key_cache("gemini_free")
            if not checked and not self.effective_agent_route():
                self.assistant.tasks = False

    def refresh_route_probes(self) -> None:
        """Probe Codex CLI & Antigravity CLI sign-in + read-only quota off the Qt UI thread."""
        codex_bin = task_codex.executable()
        codex_ok, codex_detail = task_codex.login_status(codex_bin) if codex_bin else (False, "Codex CLI not found.")
        agy_bin = command_planner.executable()
        agy_ok, agy_detail = command_planner.login_status(agy_bin) if agy_bin else (False, "Antigravity CLI not found.")
        agy_usage = command_planner.usage_status(agy_bin) if (agy_bin and agy_ok) else {"ok": False, "remainingPct": -1, "resetIso": "", "summary": ""}
        with self.lock:
            self.codex_binary = codex_bin
            self._agy_binary = agy_bin
            self._codex_signed_in = codex_ok
            self._codex_detail = codex_detail
            self._agy_signed_in = agy_ok
            self._agy_detail = agy_detail
            self._cli_probed_once = True
            self._cli_last_probed_at = self.clock()
            self.invalidate_route_key_cache()
        if agy_usage.get("ok"):
            self.route_health.set_quota_info(
                "antigravity_sub",
                int(agy_usage["remainingPct"]),
                str(agy_usage.get("resetIso") or ""),
            )

    def probe_cli_routes_async(
        self,
        *,
        force: bool = False,
        min_interval_s: float = 60.0,
        on_done=None,
    ) -> bool:
        """Start a non-blocking throttled CLI status probe; returns True if launched."""
        with self.lock:
            if self._cli_probe_in_flight:
                return False
            now = self.clock()
            if not force and self._cli_probed_once and (now - self._cli_last_probed_at) < max(0.0, float(min_interval_s)):
                return False
            self._cli_probe_in_flight = True

        def _worker():
            try:
                self.refresh_route_probes()
            except Exception:
                pass
            finally:
                with self.lock:
                    self._cli_probe_in_flight = False
                    self._cli_probed_once = True
                    self._cli_last_probed_at = self.clock()
                if callable(on_done):
                    try:
                        on_done()
                    except Exception:
                        pass

        try:
            threading.Thread(target=_worker, daemon=True, name="CtrlSpeakAgentProbe").start()
            return True
        except RuntimeError:
            with self.lock:
                self._cli_probe_in_flight = False
            return False

    def _clear_recoverable_auth_health(self, route_id: str) -> None:
        with self.lock:
            rcfg = (self.agent_routing.get("routes") or {}).get(route_id) or agent_routing.default_route_config(route_id)
        st = self.route_health.effective_status(route_id, rcfg, has_credential=True)["status"]
        if st in ("auth_failed", "unavailable"):
            self.route_health.reset_cooldown(route_id)

    def begin_route_test(self, route_id: str) -> bool:
        rid = str(route_id or "").strip().lower()
        if rid not in agent_routing.ROUTE_META:
            return False
        with self.lock:
            entry = self._route_test_state.setdefault(
                rid, {"testing": False, "lastTestOk": False, "lastTestLabel": "", "lastTestMs": 0}
            )
            if entry["testing"]:
                return False
            entry["testing"] = True
            return True

    def set_route_test_result(self, route_id: str, ok: bool, label: str, elapsed_ms: int = 0) -> dict:
        rid = str(route_id or "").strip().lower()
        clean_label = scrub(" ".join(str(label or "").split()))[:160]
        ms = max(0, int(elapsed_ms or 0))
        result = {
            "testing": False,
            "lastTestOk": bool(ok),
            "lastTestLabel": clean_label,
            "lastTestMs": ms,
        }
        if rid in agent_routing.ROUTE_META:
            with self.lock:
                self._route_test_state[rid] = dict(result)
        return dict(result, routeId=rid)

    def test_agent_route(self, route_id: str, *, generate=False) -> dict:
        """Check connectivity by default. A separate explicit action tests Gemini generation."""
        rid = str(route_id or "").strip().lower()
        if rid not in agent_routing.ROUTE_META:
            return {"routeId": rid, "testing": False, "lastTestOk": False, "lastTestLabel": "Unknown route.", "lastTestMs": 0}
        with self.lock:
            rcfg = dict((self.agent_routing.get("routes") or {}).get(rid) or agent_routing.default_route_config(rid))
            entry = self._route_test_state.setdefault(
                rid, {"testing": False, "lastTestOk": False, "lastTestLabel": "", "lastTestMs": 0}
            )
            entry["testing"] = True

        # Strict billing lock BEFORE any network or subprocess probe.
        if agent_routing.is_paid_route(rid) and not rcfg.get("paid_opt_in"):
            return self.set_route_test_result(rid, False, "Enable Paid Opt-In before testing.", 0)
        if agent_routing.is_paid_route(rid):
            ok_budget, summary = self.route_health.ledger.check_budget(rid, rcfg)
            if not ok_budget:
                return self.set_route_test_result(rid, False, summary["ledgerError"] or "Local spending limit reached.", 0)

        t0 = time.perf_counter()
        try:
            if rid == "openai_sub":
                codex_bin = task_codex.executable()
                if not codex_bin:
                    with self.lock:
                        self.codex_binary = ""
                        self._codex_signed_in = False
                        self._codex_detail = "Codex CLI not found."
                        self._cli_probed_once = True
                    return self.set_route_test_result(rid, False, "CLI not installed", 0)
                ok, detail = task_codex.login_status(codex_bin)
                ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
                with self.lock:
                    self.codex_binary = codex_bin
                    self._codex_signed_in = ok
                    self._codex_detail = detail
                    self._cli_probed_once = True
                    self._cli_last_probed_at = self.clock()
                if ok:
                    self._clear_recoverable_auth_health(rid)
                    return self.set_route_test_result(rid, True, f"Verified · ChatGPT CLI · {ms} ms", ms)
                return self.set_route_test_result(rid, False, detail or "Not signed in to Codex CLI.", ms)

            if rid == "antigravity_sub":
                agy_bin = command_planner.executable()
                if not agy_bin:
                    with self.lock:
                        self._agy_binary = ""
                        self._agy_signed_in = False
                        self._agy_detail = "Antigravity CLI not found."
                        self._cli_probed_once = True
                    return self.set_route_test_result(rid, False, "CLI not installed", 0)
                ok, detail = command_planner.login_status(agy_bin)
                usage = command_planner.usage_status(agy_bin) if ok else {"ok": False, "remainingPct": -1, "resetIso": ""}
                ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
                with self.lock:
                    self._agy_binary = agy_bin
                    self._agy_signed_in = ok
                    self._agy_detail = detail
                    self._cli_probed_once = True
                    self._cli_last_probed_at = self.clock()
                if usage.get("ok"):
                    self.route_health.set_quota_info(
                        "antigravity_sub",
                        int(usage["remainingPct"]),
                        str(usage.get("resetIso") or ""),
                    )
                if ok:
                    self._clear_recoverable_auth_health(rid)
                    if usage.get("ok") and int(usage["remainingPct"]) == 0:
                        return self.set_route_test_result(rid, False, f"Quota exhausted (0%) · {ms} ms", ms)
                    if usage.get("ok"):
                        return self.set_route_test_result(
                            rid, True, f"Verified · {int(usage['remainingPct'])}% quota · {ms} ms", ms
                        )
                    return self.set_route_test_result(rid, True, f"Verified · Antigravity CLI · {ms} ms", ms)
                return self.set_route_test_result(rid, False, detail or "Not signed in to Antigravity CLI.", ms)

            if rid == "openai_paid":
                key = task_openai.resolve_openai_key(self)
                if not key:
                    return self.set_route_test_result(rid, False, "Key needed", 0)
                ok, label, ms = task_openai.test_connection(key, rcfg["model"])
                if ok:
                    self._clear_recoverable_auth_health(rid)
                return self.set_route_test_result(rid, ok, label, ms)

            # gemini_free / gemini_paid
            def current_key():
                return (task_gemini.active_free_key(self) if rid == "gemini_free"
                        else task_gemini.resolve_gemini_key(rid, self))

            key = current_key()
            if not key:
                return self.set_route_test_result(rid, False, "Key needed", 0)

            def current():
                return (self.agent_routing["routes"][rid] == rcfg and current_key() == key
                        and (not generate or rid != "gemini_free" or credential_store.gemini_free_confirmed(key)))

            if generate:
                ok, label, ms = task_gemini.test_generation(
                    key, rcfg["model"], route_id=rid, config=rcfg, ledger=self.route_health.ledger, valid=current
                )
            else:
                ok, label, ms = task_gemini.test_connection(key, rcfg["model"], route_id=rid)
            if not current():
                return self.set_route_test_result(rid, False, "Settings changed. Test again.", 0)
            if ok and generate:
                self.route_health.record_success(rid, latency_ms=ms)
            elif ok:
                self._clear_recoverable_auth_health(rid)
            return self.set_route_test_result(rid, ok, label, ms)
        except ProviderError as err:
            ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
            if err.kind not in ("tier_unconfirmed", "invalid_response"):
                self.route_health.record_error(rid, err)
            return self.set_route_test_result(rid, False, err.safe_message, ms)
        except Exception:
            ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
            return self.set_route_test_result(rid, False, "Route test failed. Check credentials or network.", ms)

    def route_model(self, route_id: str) -> str:
        with self.lock:
            cfg = (self.agent_routing.get("routes") or {}).get(route_id) or {}
            model = str(cfg.get("model") or "").strip()
            if model in agent_routing.supported_model_ids(route_id):
                return model
            return agent_routing.default_model_for(route_id)

    def route_availability(self, *, force: bool = False) -> dict[str, bool]:
        with self.lock:
            codex_ready = bool(self.codex_binary and self._codex_signed_in)
            agy_ready = bool(self.planner or self._agy_signed_in)
            dec_ready = bool(self.decision.enabled)
            if force:
                self._free_tier_checked = 0.0
        return {
            "openai_sub": codex_ready,
            "antigravity_sub": agy_ready,
            "gemini_free": bool(self._has_agent_key("gemini_free", force=force) or dec_ready),
            "gemini_paid": self._has_agent_key("gemini_paid", force=force),
            "openai_paid": self._has_agent_key("openai_paid", force=force),
        }

    def _route_status(self, rid, cfg, has_credential):
        info = self.route_health.effective_status(rid, cfg, has_credential=has_credential)
        if rid == "gemini_free" and has_credential:
            if not self._free_tier_ready():
                info.update(status="tier_unconfirmed", cooldownRemainingS=0)
        return info

    def route_health_map(self, availability: dict[str, bool]) -> dict[str, str]:
        out: dict[str, str] = {}
        with self.lock:
            routes_cfg = self.agent_routing.get("routes") or {}
        for rid in agent_routing.ROUTE_IDS:
            cfg = routes_cfg.get(rid) or agent_routing.default_route_config(rid)
            out[rid] = self._route_status(rid, cfg, bool(availability.get(rid)))["status"]
        return out

    def set_agent_routing(self, config: dict, *, persist: bool = False) -> dict:
        normalized_cfg = agent_routing.normalize_agent_routing(config)
        with self.lock:
            if self.busy():
                raise Unavailable("Finish the current request before changing AI routing.")
            old_active = self.effective_agent_route()
            if persist:
                with config_paths.settings_lock:
                    old_saved = config_paths.settings.get("agent_routing")
                    config_paths.settings["agent_routing"] = normalized_cfg
                    if not config_paths.save_settings():
                        config_paths.settings["agent_routing"] = old_saved
                        raise Unavailable("Could not save AI routing settings.")
            for rid, rcfg in normalized_cfg["routes"].items():
                if rcfg["model"] != self.agent_routing["routes"][rid]["model"]:
                    self._route_test_state[rid]["lastTestLabel"] = ""
            self.agent_routing = normalized_cfg
            # Keep legacy task_model synced with active OpenAI route model.
            if normalized_cfg["mode"] == "pinned" and normalized_cfg["pinned_route"]:
                pinned = normalized_cfg["pinned_route"]
                self.task_provider = agent_routing.legacy_provider_for_route(pinned)
                if pinned in ("openai_sub", "openai_paid"):
                    self.task_model = normalized_cfg["routes"][pinned]["model"]
            else:
                self.task_provider = ""
            self._openai_ready_checked = 0.0
            new_active = self.effective_agent_route(force=True)
            if old_active and new_active != old_active:
                self.clear_conversation()
            if self.assistant.tasks and not new_active:
                self.assistant.tasks = False
            return normalized_cfg

    def select_agent_route(self, route_id: str, *, persist: bool = True) -> bool:
        """Quick-switcher for Agent Bar: 'auto' or one of the 5 route IDs."""
        target = str(route_id or "").strip().lower()
        with self.lock:
            if self.busy():
                return False
            updated = agent_routing.normalize_agent_routing(self.agent_routing)
            if target in ("", "auto"):
                updated["mode"] = "auto"
                updated["pinned_route"] = ""
            else:
                if target not in agent_routing.ROUTE_META:
                    return False
                cfg = updated["routes"][target]
                if agent_routing.is_paid_route(target) and not cfg.get("paid_opt_in"):
                    return False
                if not cfg.get("enabled"):
                    return False
                avail = self.route_availability(force=True)
                if not avail.get(target) or self.route_health_map(avail).get(target) == "tier_unconfirmed":
                    return False
                updated["mode"] = "pinned"
                updated["pinned_route"] = target
        try:
            self.set_agent_routing(updated, persist=persist)
            return True
        except Unavailable:
            return False

    def set_fallback_notice(self, notice: str, reason: str = "") -> None:
        with self.lock:
            self.fallback_notice = " ".join(str(notice or "").split())[:220]
            self.last_failover_reason = str(reason or "").strip()[:64]

    def dismiss_fallback_notice(self) -> None:
        with self.lock:
            self.fallback_notice = ""
            self.last_failover_reason = ""

    def set_vision_notice(self, notice: str) -> None:
        with self.lock:
            self.vision_notice = " ".join(str(notice or "").split())[:220]

    def dismiss_vision_notice(self) -> None:
        with self.lock:
            self.vision_notice = ""

    def effective_agent_route_for_goal(self, goal: str, *, force: bool = False) -> tuple[str, str, bool]:
        """Resolve route with capability-aware vision preference (never bypassing pin or Paid Opt-In)."""
        prefer_vision, _reason = agent_routing.task_prefers_vision(goal)
        avail = self.route_availability(force=force)
        health = self.route_health_map(avail)
        with self.lock:
            cfg = self.agent_routing
            chosen_legacy = self.task_provider or ""
        has_explicit_openai = self._has_explicit_openai_override() and self.openai_tasks_ready(force=force)
        if has_explicit_openai and chosen_legacy in ("", "openai"):
            if cfg["mode"] == "auto" and not avail["openai_sub"]:
                return "openai_paid", "", prefer_vision
            if cfg["mode"] == "pinned" and cfg["pinned_route"] == "openai_paid":
                return "openai_paid", "", prefer_vision
        selected, notice = agent_routing.select_preferred_route(
            cfg, avail, health, prefer_vision=prefer_vision, gemini_images=self.assistant.vision
        )
        if selected:
            return selected, notice, prefer_vision
        if has_explicit_openai and chosen_legacy in ("", "openai"):
            return "openai_paid", "", prefer_vision
        return "", notice, prefer_vision

    def next_failover_route(self, current_route: str, *, tried=()) -> str:
        avail = self.route_availability(force=False)
        health = self.route_health_map(avail)
        with self.lock:
            cfg = self.agent_routing
        return agent_routing.next_failover_route(cfg, current_route, avail, health, tried=tried)

    def _has_explicit_openai_override(self) -> bool:
        explicit = getattr(self, "openai_key", None)
        if isinstance(explicit, str) and explicit.strip():
            return True
        if task_openai.resolve_openai_key is not _ORIG_RESOLVE_OPENAI_KEY:
            return bool(task_openai.resolve_openai_key(self))
        return False

    def openai_tasks_ready(self, *, force: bool = False) -> bool:
        """Check whether an OpenAI desktop route (Codex sub or opted-in OpenAI Paid API) is ready."""
        if self._has_explicit_openai_override():
            return True
        with self.lock:
            codex_ok = bool(self.codex_binary and self._codex_signed_in)
            paid_cfg = (self.agent_routing.get("routes") or {}).get("openai_paid") or {}
            paid_enabled = bool(paid_cfg.get("paid_opt_in") and paid_cfg.get("enabled"))
        if codex_ok:
            return True
        now = time.monotonic()
        if not force and (now - self._openai_ready_checked) < 1.0:
            return self._openai_ready_cache
        ready = bool(paid_enabled and task_openai.resolve_openai_key(self))
        self._openai_ready_cache = ready
        self._openai_ready_checked = now
        return ready

    def effective_agent_route(self, *, force: bool = False) -> str:
        """Resolve the exact active 5-way route ID under priority order, opt-in, and health."""
        avail = self.route_availability(force=force)
        health = self.route_health_map(avail)
        with self.lock:
            cfg = self.agent_routing
            chosen_legacy = self.task_provider or ""
        has_explicit_openai = self._has_explicit_openai_override() and self.openai_tasks_ready(force=force)
        # Honor explicit in-memory test override (`commands.openai_key` or monkeypatched resolve_openai_key)
        # only while openai_tasks_ready() remains True.
        if has_explicit_openai and chosen_legacy in ("", "openai"):
            if cfg["mode"] == "auto" and not avail["openai_sub"]:
                return "openai_paid"
            if cfg["mode"] == "pinned" and cfg["pinned_route"] == "openai_paid":
                return "openai_paid"
        selected = agent_routing.select_initial_route(cfg, avail, health)
        if selected:
            return selected
        if has_explicit_openai and chosen_legacy in ("", "openai"):
            return "openai_paid"
        return ""

    def effective_task_provider(self, *, force: bool = False) -> str:
        """Legacy 3-way provider label ('openai' | 'helium' | 'gemini' | '') for compatibility."""
        route = self.effective_agent_route(force=force)
        if route:
            return agent_routing.legacy_provider_for_route(route)
        return ""

    def _provider_ready(self, provider: str | None = None, *, force: bool = False) -> bool:
        if provider is None:
            return bool(self.effective_agent_route(force=force))
        chosen = str(provider or "").strip().lower()
        if chosen in agent_routing.ROUTE_META:
            avail = self.route_availability(force=force)
            health = self.route_health_map(avail)
            ok, _ = agent_routing.is_route_eligible(
                chosen, self.agent_routing, has_credential=avail[chosen], health_status=health[chosen]
            )
            return ok
        if chosen == "openai":
            return self.openai_tasks_ready(force=force)
        if chosen == "helium":
            return bool(self.planner or self._agy_signed_in)
        if chosen == "gemini":
            return any(self._provider_ready(rid, force=force) for rid in agent_routing.GEMINI_ROUTES)
        return bool(self.effective_agent_route(force=force))

    def set_task_provider(self, provider: str, model: str | None = None, *, persist: bool = False):
        provider = str(provider or "").strip().lower()
        if provider not in config_paths.SUPPORTED_TASK_PROVIDERS and provider not in agent_routing.ROUTE_META:
            raise ValueError("Choose openai, gemini, helium, or auto.")
        if model is not None:
            model = str(model).strip()
            all_models = set(config_paths.SUPPORTED_TASK_MODELS)
            for rid in agent_routing.ROUTE_IDS:
                all_models.update(agent_routing.supported_model_ids(rid))
            if model not in all_models:
                raise ValueError("Choose a supported desktop task model.")
        with self.lock:
            if self.busy():
                raise Unavailable("Finish the current request before changing the task engine.")
            new_model = self.task_model if model is None else model
            updated_routing = agent_routing.normalize_agent_routing(self.agent_routing)
            if provider == "":
                updated_routing["mode"] = "auto"
                updated_routing["pinned_route"] = ""
            elif provider in agent_routing.ROUTE_META:
                updated_routing["mode"] = "pinned"
                updated_routing["pinned_route"] = provider
                if model and model in agent_routing.supported_model_ids(provider):
                    updated_routing["routes"][provider]["model"] = model
            elif provider == "helium":
                updated_routing["mode"] = "pinned"
                updated_routing["pinned_route"] = "antigravity_sub"
                if model and model in agent_routing.supported_model_ids("antigravity_sub"):
                    updated_routing["routes"]["antigravity_sub"]["model"] = model
            elif provider == "gemini":
                updated_routing["mode"] = "pinned"
                updated_routing["pinned_route"] = "gemini_free"
                if model and model in agent_routing.supported_model_ids("gemini_free"):
                    updated_routing["routes"]["gemini_free"]["model"] = model
            elif provider == "openai":
                paid_ready = (
                    updated_routing["routes"]["openai_paid"]["paid_opt_in"]
                    and updated_routing["routes"]["openai_paid"]["enabled"]
                ) or bool(getattr(self, "openai_key", None))
                target_openai = "openai_paid" if (paid_ready or not (self.codex_binary and self._codex_signed_in)) else "openai_sub"
                updated_routing["mode"] = "pinned"
                updated_routing["pinned_route"] = target_openai
                if new_model in agent_routing.supported_model_ids(target_openai):
                    updated_routing["routes"][target_openai]["model"] = new_model
            if persist:
                with config_paths.settings_lock:
                    old_provider = config_paths.settings.get("task_provider")
                    old_model = config_paths.settings.get("task_model")
                    old_routing = config_paths.settings.get("agent_routing")
                    config_paths.settings["task_provider"] = provider if provider in config_paths.SUPPORTED_TASK_PROVIDERS else agent_routing.legacy_provider_for_route(provider)
                    if new_model in config_paths.SUPPORTED_TASK_MODELS:
                        config_paths.settings["task_model"] = new_model
                    config_paths.settings["agent_routing"] = updated_routing
                    if not config_paths.save_settings():
                        config_paths.settings["task_provider"] = old_provider
                        config_paths.settings["task_model"] = old_model
                        config_paths.settings["agent_routing"] = old_routing
                        raise Unavailable("Could not save task engine settings.")
            if provider != self.task_provider or new_model != self.task_model:
                self.clear_conversation()
            self.agent_routing = updated_routing
            self.task_provider = provider if provider in config_paths.SUPPORTED_TASK_PROVIDERS else agent_routing.legacy_provider_for_route(provider)
            self.task_model = new_model
            self._openai_ready_checked = 0.0
            if self.assistant.tasks and not self._provider_ready(provider, force=True):
                self.assistant.tasks = False

    def agent_routing_snapshot(self, *, force_keys: bool = False) -> dict:
        """Build complete UI-ready agentRouting state matching AuroraBridge contract (zero secrets)."""
        avail = self.route_availability(force=force_keys)
        active = self.effective_agent_route(force=force_keys)
        try:
            stt_has_openai = bool(credential_store.load_openai_api_key())
        except credential_store.CredentialStorageError:
            stt_has_openai = False
        try:
            has_legacy_decision = bool(credential_store.load_decision())
        except credential_store.CredentialStorageError:
            has_legacy_decision = False
        with self.lock:
            cfg = agent_routing.normalize_agent_routing(self.agent_routing)
            codex_detail = self._codex_detail
            agy_detail = self._agy_detail
            probing_cli = bool(self._cli_probe_in_flight)
            probed_once = bool(self._cli_probed_once)
            codex_installed = bool(self.codex_binary) if probed_once else True
            agy_installed = bool(self.planner or self._agy_binary) if probed_once else True
            test_states = {rid: dict(self._route_test_state.get(rid) or {}) for rid in agent_routing.ROUTE_IDS}
            fallback_notice = self.fallback_notice
            last_reason = self.last_failover_reason
            vision_notice = self.vision_notice
            dec_enabled = bool(self.decision.enabled)

        routes_out = []
        for rank, rid in enumerate(cfg["route_order"], start=1):
            meta = agent_routing.ROUTE_META[rid]
            rcfg = cfg["routes"][rid]
            has_cred = bool(avail.get(rid))
            hinfo = self._route_status(rid, rcfg, has_cred)
            spend = self.route_health.ledger.snapshot(rid, rcfg)
            st = hinfo["status"]
            eligible, _elig_reason = agent_routing.is_route_eligible(
                rid, cfg, has_credential=has_cred, health_status=st
            )
            cli_installed = codex_installed if rid == "openai_sub" else (agy_installed if rid == "antigravity_sub" else True)
            tstate = test_states.get(rid) or {}
            if rid == "openai_sub":
                auth_detail = "Checking Codex CLI..." if probing_cli else codex_detail
            elif rid == "antigravity_sub":
                auth_detail = "Checking Antigravity CLI..." if probing_cli else ("Signed in to Antigravity CLI" if has_cred else agy_detail)
            elif rid == "gemini_free":
                if self._has_agent_key("gemini_free"):
                    auth_detail = "Dedicated Gemini Free API key saved"
                elif dec_enabled:
                    auth_detail = "Using active legacy Decision 2 session key"
                else:
                    auth_detail = "No Gemini Free API key saved"
            elif rid == "gemini_paid":
                auth_detail = "Dedicated Gemini Paid API key saved" if has_cred else "No Gemini Paid API key saved"
            else:
                auth_detail = "Dedicated OpenAI Paid API key saved" if has_cred else "No OpenAI Paid API key saved (separate from Dictation)"

            routes_out.append({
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
                "hasCredential": has_cred,
                "authDetail": auth_detail,
                "hasDedicatedKey": self._has_agent_key(rid) if rid == "gemini_free" else has_cred,
                "freeTierConfirmed": rid == "gemini_free" and has_cred and st != "tier_unconfirmed",
                "quotaRemainingPct": int(hinfo["quotaRemainingPct"]),
                "quotaResetIso": str(hinfo["quotaResetIso"] or ""),
                "status": st,
                "statusLabel": status_display_label(
                    st,
                    enabled=bool(rcfg["enabled"]),
                    paid=bool(meta["paid"]),
                    paid_opt_in=bool(rcfg["paid_opt_in"]),
                    has_credential=has_cred,
                    cooldown_s=int(hinfo["cooldownRemainingS"]),
                    auth_kind=str(meta["authKind"]),
                    probing=probing_cli,
                    cli_installed=cli_installed,
                ),
                "cooldownRemainingS": int(hinfo["cooldownRemainingS"]),
                "lastError": str(hinfo["lastError"] or ""),
                "eligible": eligible,
                "testing": bool(tstate.get("testing", False)),
                "lastTestOk": bool(tstate.get("lastTestOk", False)),
                "lastTestLabel": str(tstate.get("lastTestLabel") or ""),
                "lastTestMs": int(tstate.get("lastTestMs") or 0),
                "promoCreditUsd": float(rcfg["promo_credit_usd"]),
                "promoExpiry": str(rcfg["promo_expiry"]),
                "ledgerAvailable": spend["ledgerAvailable"],
                "pendingSpend": spend["pendingSpend"],
                "promoRemainingUsd": float(spend["promoRemainingUsd"]),
                "spendingLimitUsd": float(rcfg["spending_limit_usd"]),
                "estimatedSpendUsd": float(spend["estimatedSpendUsd"]),
                "billedSpendUsd": float(spend["billedSpendUsd"]),
                "promoUsedUsd": float(spend["promoUsedUsd"]),
                "calls": int(spend["calls"]),
                "inputTokens": int(spend["inputTokens"]),
                "outputTokens": int(spend["outputTokens"]),
                "avgLatencyMs": int(hinfo.get("avgLatencyMs", 0)),
                "lastLatencyMs": int(hinfo.get("lastLatencyMs", 0)),
                "successRatePct": int(hinfo.get("successRatePct", -1)),
                "recentSuccesses": int(hinfo.get("recentSuccesses", 0)),
                "recentFailures": int(hinfo.get("recentFailures", 0)),
                "budgetUsagePct": int(spend.get("budgetUsagePct", 0)),
                "budgetWarning": bool(spend.get("budgetWarning", False)),
                "promoDaysLeft": int(spend.get("promoDaysLeft", -1)),
                "promoExpiringSoon": bool(spend.get("promoExpiringSoon", False)),
            })

        active_model = self.route_model(active) if active else ""
        return {
            "mode": cfg["mode"],
            "pinnedRoute": cfg["pinned_route"],
            "activeRoute": active,
            "activeRouteLabel": agent_routing.route_label(active, short=True) if active else "No engine ready",
            "activeModel": active_model,
            "activeModelLabel": agent_routing.model_label(active, active_model) if active else "",
            "probingCli": probing_cli,
            "fallbackNotice": fallback_notice,
            "lastFailoverReason": last_reason,
            "visionNotice": vision_notice,
            "sttHasOpenAIKey": stt_has_openai,
            "hasLegacyDecisionKey": has_legacy_decision,
            "routes": routes_out,
        }

    @property
    def agent_reply(self) -> str:
        with self.lock:
            return self.conversation.last_reply

    def set_annotations(self, marks, *, ttl=45.0, observation=None, owner=None, previous=None):
        """Resolve native bounds without a command lock, then publish for the same live request only."""
        cleaned = [dict(m) for m in (marks or ()) if isinstance(m, dict)]
        # WindowFromPoint and GetWindowText can need our own Qt thread. The
        # GUI must be free to poll or cancel while a worker is waiting on it.
        kept = cleaned
        anchor_ids: tuple[str, ...] = ()
        try:
            if ann.bind_anchors is not ann._ORIG_BIND_ANCHORS:
                anchors = ann.bind_anchors(observation, cleaned)
                anchor_ids = tuple(
                    str(m.get("id") or "") for m in cleaned if m.get("targetRect") or m.get("rect")
                )
            else:
                kept, anchors, anchor_ids = ann.bind_anchors_per_mark(observation, cleaned)
                if cleaned and not kept:
                    anchors = None
        except (OSError, Unavailable):
            anchors = None
        with self.lock:
            if owner is not None and (self.request is not owner or owner.cancelled.is_set()):
                return False
            if previous is not None and self.annotations is not previous:
                return False
            if anchors is None:
                self.clear_annotations()
                return False
            self.annotations = kept
            self._anchors = anchors
            self._anchor_ids = anchor_ids
            self._anchor_due = self.clock() + ann.ANCHOR_CHECK_SECONDS
            has_unpinned = any(not m.get("pin") for m in kept)
            self.annotations_until = (self.clock() + max(1.0, float(ttl))) if has_unpinned else 0.0
            return True

    def clear_annotations(self, *, keep_pinned: bool = False):
        with self.lock:
            if keep_pinned:
                kept = [dict(m) for m in self.annotations if m.get("pin")]
                if kept:
                    kept_ids = {str(m.get("id") or "") for m in kept}
                    self.annotations = kept
                    if len(self._anchor_ids) == len(self._anchors):
                        paired = [(mid, a) for mid, a in zip(self._anchor_ids, self._anchors) if mid in kept_ids]
                        self._anchor_ids = tuple(mid for mid, _ in paired)
                        self._anchors = tuple(a for _, a in paired)
                    self.annotations_until = 0.0
                    return
            self.annotations = []
            self._anchors = ()
            self._anchor_ids = ()
            self._anchor_due = self.annotations_until = 0.

    def _check_anchors(self):
        with self.lock:
            if not self._anchors or self.clock() < self._anchor_due:
                return
            anchors = self._anchors
            self._anchor_due = self.clock() + ann.ANCHOR_CHECK_SECONDS
        # Do not hold the command lock while asking Windows about another app.
        if not ann.anchors_current(anchors):
            with self.lock:
                if anchors is self._anchors:
                    self.clear_annotations(keep_pinned=True)
                    if self.guide:
                        self.guide.notice = "Window changed · Check screen for a fresh highlight."

    def marks_after_input(self, point=None):
        """A physical edit invalidates unpinned hints. Keep pinned notes and never call a model."""
        with self.lock:
            if self.guide:
                self.guide_interaction(point)
            elif self.annotations:
                self.clear_annotations(keep_pinned=True)

    def set_batch_progress(self, step: int, total: int, label: str = "") -> None:
        with self.lock:
            self.batch_step = max(0, int(step))
            self.batch_total = max(0, int(total))
            self.batch_label = str(label or "").strip()[:48]

    def set_elevated_notice(self, notice: str = "") -> None:
        with self.lock:
            self.elevated_notice = " ".join(str(notice or "").split())[:220]

    @staticmethod
    def discard_capture():
        from utils import task_desktop
        task_desktop._clear_prefetched()

    def _route_uses_full_desktop(self, route_id: str) -> bool:
        if route_id in agent_routing.GEMINI_ROUTES:
            return self.assistant.gemini_scope == "desktop"
        return route_id in ("openai_sub", "openai_paid")

    def set_approval_mode(self, mode: str) -> str:
        value = str(mode or "").strip().lower()
        if value not in config_paths.SUPPORTED_APPROVAL_MODES:
            raise ValueError("Choose No approval, Dangerous only, or Every action.")
        with self.lock:
            self.approval_mode = value
            return value

    def emit_pointer_event(self, point, kind: str = "click") -> None:
        """Publish target physical pixel coordinates so the visual arrow tracks every move/click."""
        if point is None or len(point) < 2:
            return
        with self.lock:
            self.pointer_target = [int(round(point[0])), int(round(point[1]))]
            self.pointer_kind = str(kind or "click")
            self.pointer_event_seq += 1

    def enqueue_prompt(self, text: str) -> bool:
        """Queue a spoken follow-up request while a task is running, or stop immediately on stop words."""
        clean = scrub(" ".join(str(text or "").split()))[:600]
        if not clean:
            return False
        if _is_stop_phrase(clean):
            self.cancel()
            return True
        with self.lock:
            if not self.enabled or not self.assistant.enabled:
                return False
            self._queued_prompts.append(clean)
            return True

    def queue_state(self) -> dict:
        """Dock-only queued spoken prompts (stays outside snapshot() and diagnostics)."""
        with self.lock:
            return {"queuedPrompts": list(self._queued_prompts)}

    def clear_queue(self) -> int:
        with self.lock:
            count = len(self._queued_prompts)
            self._queued_prompts.clear()
            return count

    def remove_queued(self, index: int) -> bool:
        with self.lock:
            idx = int(index)
            if idx < 0 or idx >= len(self._queued_prompts):
                return False
            items = list(self._queued_prompts)
            del items[idx]
            self._queued_prompts = deque(items, maxlen=8)
            return True

    def _stop_bg_listener(self) -> None:
        self._bg_listen_stop.set()
        self._bg_listening = False

    def _maybe_start_bg_listener(self, job) -> bool:
        """Start the background queuing listener when a task runs with continuous listening active."""
        owner = getattr(self.host, "_dictation_controller", None)
        if owner is None or not getattr(owner, "mouse_ready", False):
            return False
        return self._start_bg_listener(job)

    def _start_bg_listener(self, job) -> bool:
        with self.lock:
            if (self._bg_listening or not self.continuous_listening_enabled()
                    or not self.assistant.live or self.request is not job
                    or not self.host.client_enabled or job.ask_only or job.guide):
                return False
            if not callable(getattr(self.host, "record_audio", None)) or not getattr(self.host, "RATE", None):
                return False
            self._bg_listen_stop.clear()
            self._bg_listening = True
            worker = threading.Thread(
                target=self._listen_queued,
                args=(job,),
                daemon=True,
                name="CtrlSpeakQueueListen",
            )
            self._bg_listen_thread = worker
        try:
            worker.start()
            return True
        except RuntimeError:
            with self.lock:
                self._bg_listening = False
            return False

    def _listen_queued(self, job) -> None:
        """Capture spoken follow-up commands or stop phrases while a task is actively running."""
        try:
            from utils.freefall.vad import EnergyVAD, rms_dbfs
            while True:
                with self.lock:
                    keep_going = (
                        self.request is job
                        and not job.cancelled.is_set()
                        and not self._bg_listen_stop.is_set()
                        and self.assistant.live
                        and self.continuous_listening_enabled()
                        and self.host.client_enabled
                    )
                if not keep_going:
                    return
                if self.speaker.active or self.speaker.guarded or self.host.is_transcription_busy():
                    if self._bg_listen_stop.wait(0.1):
                        return
                    continue
                stop_evt = threading.Event()
                path = self.host.create_recording_file_path()
                captured = {"done": False}
                try:
                    vad = EnergyVAD(rate=self.host.RATE, max_utterance_s=20)
                    cal_target = max(1, int(self.host.RATE * 0.15))
                    cal_samples = 0
                    cal_dbs = []
                    cal_chunks = []
                    calibrated = False

                    def listen_chunk(chunk):
                        if self._bg_listen_stop.is_set() or job.cancelled.is_set() or self.request is not job:
                            stop_evt.set()
                            return None
                        for event in vad.feed(chunk, emit_speech=False):
                            if event.kind == "end":
                                captured["done"] = True
                                return event.pcm
                        return None

                    def endpoint(chunk):
                        nonlocal cal_samples, calibrated
                        if self._bg_listen_stop.is_set() or job.cancelled.is_set() or self.request is not job:
                            stop_evt.set()
                            return None
                        db = rms_dbfs(chunk)
                        if not calibrated:
                            cal_dbs.append(db)
                            cal_chunks.append(chunk)
                            cal_samples += len(chunk) // 2
                            if cal_samples < cal_target:
                                return None
                            calibrated = True
                            floor = min(cal_dbs) if cal_dbs else -60.0
                            spread = (max(cal_dbs) - floor) if cal_dbs else 0.0
                            vad.noise_db = max(-65.0, min(-24.0 if spread <= 4.0 and floor <= -24.0 else -34.0, floor))
                            if floor > -24.0 or spread >= vad.margin_db:
                                for prior in cal_chunks:
                                    pcm = listen_chunk(prior)
                                    if pcm:
                                        return pcm
                            cal_chunks.clear()
                            return None
                        return listen_chunk(chunk)

                    self.host._set_pyaudio_capture_pending(True)
                    try:
                        self.host.record_audio(path, stop_evt, endpoint=endpoint)
                    finally:
                        self.host._set_pyaudio_capture_pending(False)
                    if (self._bg_listen_stop.is_set() or job.cancelled.is_set()
                            or not captured["done"] or not Path(path).is_file() or Path(path).stat().st_size < 128):
                        continue
                    text, _route = recognize(path, self._bg_listen_stop, self.host)
                    clean = str(text or "").strip()
                    if clean:
                        if _is_stop_phrase(clean):
                            self.cancel()
                            return
                        self.enqueue_prompt(clean)
                except Exception:
                    if self._bg_listen_stop.wait(0.25):
                        return
                finally:
                    self.host.cleanup_recording_file(path)
        finally:
            with self.lock:
                self._bg_listening = False

    def _launch_queued_prompt(self, text: str) -> None:
        """Start the next queued spoken request cleanly after the prior task releases its lock."""
        try:
            prev_worker = self.worker
            if prev_worker is not None and prev_worker is not threading.current_thread() and prev_worker.is_alive():
                prev_worker.join(timeout=2.0)
            with getattr(self.host, "_transcription_state_lock", nullcontext()):
                if getattr(self.host, "is_transcription_busy", lambda: False)():
                    return
                with self.lock:
                    if (not self.enabled or not self.assistant.enabled or self.busy()
                            or not self.host.client_enabled or not text.strip()):
                        return
                    self.serial += 1
                    self.elevated_notice = ""
                    self.batch_step = self.batch_total = 0
                    self.batch_label = ""
                    job = self.request = Request(
                        self.serial, self.clock(), self.desktop.foreground(),
                        route="Voice · Queued", voice=True, guide=self.guide, ask_only=self.ask_only,
                    )
                    self.phase, self.title, self.message = "checking", "Running queued command", ""
                    self._spawn(job, lambda request: self.propose(request, text))
        except Exception:
            pass

    def set_gemini_scope(self, scope: str) -> bool:
        """Allow revocation at any time, never expand a running request."""
        levels = ("text", "window", "desktop")
        norm = "desktop" if str(scope or "").strip().lower() == "all" else str(scope or "").strip().lower()
        with self.lock:
            if norm not in levels or (norm != "text" and not self.assistant.enabled):
                return False
            current = self.assistant.gemini_scope
            if current == norm:
                return True
            if self.busy():
                if levels.index(norm) > levels.index(current):
                    return False
                self.cancel(preserve_pause=False)
            self.assistant.gemini_scope = norm
            self.discard_capture()
            self.vision_notice = ""
            return True

    def prepare_capture(self, active_target=None) -> bool:
        """Warm-capture full desktop + UIA ahead of Turn 1 (Agent Bar open or voice command)."""
        with self.lock:
            if not (self.enabled and self.assistant.enabled and self.assistant.tasks) or self.busy() or self.guide or self.ask_only:
                return False
            route_id = self.effective_agent_route()
            uses_desktop = self._route_uses_full_desktop(route_id)
        if not uses_desktop:
            return False
        try:
            from utils import task_desktop
            return bool(task_desktop.prefetch_desktop(active_target, **task_desktop.overview_options(self)))
        except Exception:
            return False

    def set_ask_only(self, enabled):
        """Switch interaction modes only at an idle boundary. Never submit a draft."""
        with self.lock:
            if (type(enabled) is not bool or self.busy() or self.guide or not self.assistant.enabled
                    or (enabled and not self.assistant.tasks)):
                return False
            if self.ask_only != enabled:
                self.pause_listening()
                self.clear_conversation()
                self.clear_annotations()
                self.assistant.clear_numbers()
                self.assistant.previous = self.assistant.last_hit = self.assistant.last_tab = None
                self.ask_only = enabled
                self.phase, self.title, self.message = "idle", "Ready", ""
            return True

    def guide_action(self, action):
        """Review text locally. Only an explicit Next or Check request gets a new observation."""
        with self.lock:
            guide = self.guide
            if not guide:
                return False
            if action == "end":
                if self.request:
                    self.cancel(preserve_pause=False)
                else:
                    self.clear_conversation()
                return True
            if self.busy() or action not in ("next", "back", "check"):
                return False
            self.pause_listening()
            self.clear_annotations()
            if action == "back" or (action == "next" and guide.cursor < len(guide.hints) - 1):
                return guide.move(-1 if action == "back" else 1, self.clock())
            if guide.complete and action == "next":
                return False
        # Lock order is host transcription lock, then Commands lock. Recheck
        # the exact guide when enqueueing so an expired click can never act.
        prompt = ("Recheck this step against the current screen." if action == "check" else
                  "Check the current screen. Show the next step only if the previous one worked.")
        return self.run_text(prompt, require_guide=guide, refresh_hint=action == "check")

    def guide_interaction(self, point=None):
        """Drop old marks on user interaction. Never call a model or click for the user."""
        with self.lock:
            if not self.guide or self.request:
                return
            if point is not None:
                for mark in self.annotations:
                    rect = mark.get("targetRect") or mark.get("rect")
                    if rect:
                        x, y, w, h = rect
                        if x <= point[0] < x + w and y <= point[1] < y + h:
                            self.guide.touched = True
            if self.annotations:
                self.clear_annotations()
                self.guide.notice = ("Highlight selected · Next checks the result." if self.guide.touched
                                     else "Screen changed · Check screen to refresh.")

    def read_reply(self):
        """Read just the current reply on explicit request, never a previous turn."""
        with getattr(self.host, "_transcription_state_lock", nullcontext()):
            if getattr(self.host, "is_transcription_busy", lambda: False)():
                return False
            with self.lock:
                if self.busy() or not self.assistant.enabled or not self.host.client_enabled:
                    return False
                if self.ask_notice:
                    return False
                if self.guide and self.guide.text:
                    self.pause_listening()
                    return self.speaker.speak(self.guide.text)
                if (self.conversation.reply_kind not in ("question", "reply") or not self.conversation_context()):
                    return False
                self.pause_listening()
                return self.speaker.speak(self.conversation.last_reply)

    def clear_conversation(self) -> None:
        with self.lock:
            self.speaker.stop()
            self.ask_notice = ""
            if self.ask_only:
                self.clear_annotations()
            if self.guide:
                self.guide = None
                self.assistant.live = False
                self.clear_annotations()
            if self.followup_until:
                self.pause_listening()
            self.discard_capture()
            self.conversation.clear()
            self.task_detail = ""
            self.elevated_notice = ""
            if not self.request:
                self.heard = ""
                self.until = 0

    def _expire_conversation(self, provider):
        # Called under the command lock, including between polls. A change in
        # Auto routing is just as significant as changing the engine by hand.
        conv = self.conversation
        if conv.active() and ((conv.provider and conv.provider != provider)
                              or self.clock() - conv.updated_at >= CONVERSATION_TTL):
            conv.clear()
            self.speaker.stop()
            self.task_detail = ""
            self.ask_notice = ""
            self.heard = ""
            if self.followup_until:
                self.pause_listening()

    def conversation_card(self) -> dict:
        """Local dock-only view of the active reply/question/paused card (never logged)."""
        with self.lock:
            if self.guide:
                return dict(reply=self.guide.text or "Check the screen for the first step.",
                            replyKind="guide", awaitingReply=False, pausedTask=False,
                            persistentCard=True, hasConversation=True, turns=len(self.guide.hints))
            conv = self.conversation
            if conv.active():
                self._expire_conversation(self.effective_task_provider())
            if self.ask_notice:
                return dict(reply=self.ask_notice, replyKind="notice", awaitingReply=False, pausedTask=False,
                            persistentCard=True, hasConversation=True, turns=len(conv.turns))
            # Only previous assistant replies may be browsed. No prompts,
            # step arguments, screen observations or executable actions.
            previous = [entry["text"] for entry in conv.turns[:-1]
                        if entry["role"] == "assistant" and entry["kind"] in ("question", "reply", "done")]
            return {
                "earlierReplies": previous[-2:][::-1] if conv.last_reply else [],
                "reply": conv.last_reply or self.task_detail,
                "replyKind": conv.reply_kind,
                "awaitingReply": conv.reply_kind == "question",
                "pausedTask": conv.reply_kind == "paused",
                "persistentCard": conv.persistent(),
                "hasConversation": conv.active(),
                "turns": len(conv.turns),
            }

    def conversation_context(self) -> dict | None:
        """Return in-memory continuity payload for task_model.next_turn(), or None when empty."""
        with self.lock:
            conv = self.conversation
            if not conv.active():
                return None
            self._expire_conversation(self.effective_task_provider())
            if not conv.active():
                return None
            ctx = {}
            if (conv.pending_question or conv.paused_goal) and conv.original_goal:
                ctx["original_goal"] = conv.original_goal
            if conv.pending_question:
                ctx["pending_question"] = conv.pending_question
            if conv.paused_goal:
                ctx["paused_goal"] = conv.paused_goal
            if conv.paused_steps:
                ctx["paused_steps"] = [dict(step) for step in conv.paused_steps[-8:]]
            if conv.turns and (conv.pending_question or conv.paused_goal or conv.reply_kind in ("reply", "done")):
                ctx["turns"] = [dict(entry) for entry in conv.turns[-6:]]
            return ctx or None

    def record_conversation(self, *, goal: str, kind: str, reply: str, steps: list | None = None) -> None:
        with self.lock:
            conv = self.conversation
            owner = getattr(getattr(self.request, "task", None), "provider", "")
            provider = owner or self.effective_task_provider()
            self._expire_conversation(provider)
            conv.provider = provider
            clean_goal = scrub(" ".join(str(goal or "").split()))[:600]
            clean_reply = scrub(str(reply or "").strip())[:MAX_REPLY_CHARS]
            if not conv.original_goal or not (conv.pending_question or conv.paused_goal):
                conv.original_goal = clean_goal
            if clean_goal:
                conv.turns.append({"role": "user", "kind": "followup" if (conv.pending_question or conv.paused_goal) else "goal", "text": clean_goal})
            if clean_reply:
                conv.turns.append({"role": "assistant", "kind": kind, "text": clean_reply})
            if len(conv.turns) > 6:
                del conv.turns[:-6]
            conv.last_reply = clean_reply
            conv.reply_kind = kind
            conv.pending_question = clean_reply if kind == "question" else ""
            conv.paused_goal = clean_goal if kind == "paused" else ""
            conv.paused_steps = _paused_actions(steps) if kind == "paused" else []
            conv.updated_at = self.clock()
            if self.request is not None:
                self.request.answer_kind = kind

    def _allow_followup(self):
        """Only an explicitly enabled, still-current voice conversation may reopen the mic."""
        return (self.host.settings.get("assistant_voice_followups") is True
                and self.enabled and self.host.client_enabled and self.assistant.enabled
                and self.assistant.tasks and not getattr(self, "dock_input_focused", False)
                and self.conversation.reply_kind in ("question", "reply")
                and bool(self.conversation.provider)
                and self.conversation.provider == self.effective_task_provider())

    def pause_from_bar(self, number):
        """Handle the button release once, even if the mouse hook already stopped the task."""
        with self.lock:
            if number != self.serial:
                return False
            if self.phase == "listening" or (self.request is None and self.assistant.live):
                return self.pause_listening()
            if self.request is None or self.request.number != number:
                return False
            return self.cancel()

    def continuous_listening_enabled(self) -> bool:
        settings = getattr(self.host, "settings", None) or {}
        return bool(self.enabled and self.assistant.enabled and settings.get("assistant_start_listening") is True)

    def yield_listening_for_dictation(self) -> bool:
        """Yield the microphone cleanly for dictation without permanently killing continuous listening."""
        with self.lock:
            self._stop_bg_listener()
            job = self.request
            if job and self.phase != "listening":
                return False
            was_continuous = bool(
                self.assistant.live
                and not self.followup_until
                and self.continuous_listening_enabled()
            )
            self.pause_listening()
            if was_continuous:
                self._resume_live_after_dictation = True
            return True

    def _recycle_listening(self, job) -> None:
        """Silently refresh an idle continuous-listening capture after 90s without uploading silence."""
        if job is not self.request:
            return
        self.discard_capture()
        self.request = None
        job.cancelled.set()
        job.stop.set()
        self.level = 0.0
        self.listen_after = self.clock() + 0.25
        self.phase = "result" if self.conversation.persistent() else "idle"
        self.title, self.message = "Ready", ""
        self.until = 0
        # Keep self.assistant.live = True so the controller tick re-arms cleanly.

    def pause_listening(self):
        """Discard unsubmitted microphone audio. Keep a previous reply available for typing."""
        with self.lock:
            self._resume_live_after_dictation = False
            self._stop_bg_listener()
            job = self.request
            if job and self.phase != "listening":
                return False
            self.speaker.stop()
            self.assistant.live = False
            self.followup_until = self.level = 0.
            if job:
                job.cancelled.set()
                job.stop.set()
                self.request = None
                self.discard_capture()
                self.phase = "result" if self.conversation.persistent() else "idle"
                self.title, self.message = "Ready", "Microphone paused"
                self.heard = ""
                self.until = 0
            return True

    def prompt_history_state(self) -> dict:
        """Dock-only in-memory prompt history (never in snapshot(), logs, disk, or diagnostics)."""
        with self.lock:
            return {
                "promptHistory": list(self._prompt_history),
                "lastPrompt": self._last_user_prompt,
            }

    def snapshot(self):
        with self.lock:
            now = self.clock()
            job = self.request
            running_task = bool(job and job.task)
            step = min(len(job.task.history) + 1, TASK_LIMIT) if running_task else 0
            phase = (getattr(job.task, "activity", "")
                     if running_task and self.phase in ("checking", "aiming") else "")
            seconds = max(0, int(now - (job.released or job.started))) if phase else 0
            conv = self.conversation
            active_route = (getattr(job.task, "route_id", "") if running_task else "") or self.effective_agent_route()
            active_model = (getattr(job.task, "model", "") if running_task else "") or (self.route_model(active_route) if active_route else "")
            avail = self.route_availability()
            cfg = self.agent_routing
            compact_routes = []
            probing_cli = bool(self._cli_probe_in_flight)
            probed_once = bool(self._cli_probed_once)
            codex_installed = bool(self.codex_binary) if probed_once else True
            agy_installed = bool(self.planner or self._agy_binary) if probed_once else True
            for rid in cfg["route_order"]:
                meta = agent_routing.ROUTE_META[rid]
                rcfg = cfg["routes"][rid]
                has_cred = bool(avail.get(rid))
                hinfo = self._route_status(rid, rcfg, has_cred)
                ok, _ = agent_routing.is_route_eligible(rid, cfg, has_credential=has_cred, health_status=hinfo["status"])
                cli_installed = codex_installed if rid == "openai_sub" else (agy_installed if rid == "antigravity_sub" else True)
                compact_routes.append({
                    "id": rid,
                    "label": meta["label"],
                    "shortLabel": meta["shortLabel"],
                    "model": rcfg["model"],
                    "modelLabel": agent_routing.model_label(rid, rcfg["model"]),
                    "tierBadge": meta["tierBadge"],
                    "enabled": bool(rcfg["enabled"]),
                    "paid": bool(meta["paid"]),
                    "paidOptIn": bool(rcfg["paid_opt_in"]),
                    "hasCredential": has_cred,
                    "status": hinfo["status"],
                    "statusLabel": status_display_label(
                        hinfo["status"],
                        enabled=bool(rcfg["enabled"]),
                        paid=bool(meta["paid"]),
                        paid_opt_in=bool(rcfg["paid_opt_in"]),
                        has_credential=has_cred,
                        cooldown_s=int(hinfo["cooldownRemainingS"]),
                        auth_kind=str(meta["authKind"]),
                        probing=probing_cli,
                        cli_installed=cli_installed,
                    ),
                    "eligible": ok,
                })
            pinned_count = sum(1 for m in self.annotations if m.get("pin"))
            return dict(enabled=self.enabled, actions=self.actions, read=self.read, key=self.key,
                        phase=self.phase, title=self.title, message=self.message,
                        ai=self.decision.public(), helium=bool(self.planner),
                        taskProvider=self.task_provider,
                        effectiveTaskProvider=self.effective_task_provider(),
                        agentRouteId=active_route,
                        agentRouteLabel=agent_routing.route_label(active_route, short=True) if active_route else "",
                        agentModelLabel=agent_routing.model_label(active_route, active_model) if active_route else "",
                        agentRoutingMode=cfg["mode"],
                        fallbackNotice=self.fallback_notice,
                        visionNotice=self.vision_notice,
                        agentRoutes=compact_routes,
                        taskModel=self.task_model,
                        taskModels=list(config_paths.SUPPORTED_TASK_MODELS),
                        openaiTasksReady=self.openai_tasks_ready(),
                        step=step, maxSteps=TASK_LIMIT, taskPhase=phase, taskSeconds=seconds,
                        batchStep=self.batch_step,
                        batchTotal=self.batch_total,
                        batchLabel=self.batch_label,
                        elevatedNotice=self.elevated_notice,
                        askOnly=self.ask_only, askNotice=self.ask_notice,
                        awaitingReply=conv.reply_kind == "question",
                        pausedTask=conv.reply_kind == "paused",
                        replyKind="guide" if self.guide else conv.reply_kind,
                        persistentCard=bool(self.guide or self.ask_notice or conv.persistent()),
                        hasConversation=bool(self.guide or self.ask_notice or conv.active()),
                        **(self.guide.snapshot() if self.guide else {"guideActive": False}),
                        conversationTurns=len(conv.turns),
                        followupSeconds=max(0, min(FOLLOWUP_SECONDS, int(self.followup_until - now + .999))),
                        followupActive=bool(self.followup_until),
                        readingReply=self.speaker.active,
                        micPending=bool(job and self.phase == "listening" and self.speaker.guarded),
                        speechNotice=self.speaker.error,
                        reducedMotion=self.host.settings.get("reduced_motion") is True,
                        voiceDetected=bool(job and job.speaking and self.phase == "listening"),
                        assistant=self.assistant.enabled, vision=self.assistant.vision, handsFree=self.assistant.live,
                        geminiScope=self.assistant.gemini_scope,
                        approvalMode=self.approval_mode,
                        queuedCount=len(self._queued_prompts),
                        pointerTarget=list(self.pointer_target) if self.pointer_target else None,
                        pointerKind=self.pointer_kind,
                        pointerEventSeq=self.pointer_event_seq,
                        tasks=self.assistant.tasks, runningTask=running_task,
                        canSteer=bool(running_task and self.assistant.enabled and not self.guide
                                      and not self.ask_only and getattr(job.task, "autonomous", False)),
                        numberPage=self.assistant.page+1, numberPages=len(self.assistant.pages),
                        numbers=self.assistant.points(),
                        annotations=[dict(m) for m in self.annotations],
                        pinnedAnnotationCount=pinned_count,
                        hasPinnedAnnotations=pinned_count > 0,
                        choices=[h.caption for h in job.choices] if job else [],
                        number=self.serial, busy=self.busy(), history=list(self.history),
                        lastRun=json.loads(self._last_task_report) if self._last_task_report else {},
                        recentRuns=[dict(r) for r in self._recent_runs],
                        steps=list(job.steps) if job else [], index=job.index if job else 0,
                        source=job.source if job else "",
                        rect=self.rect, visible=bool(job or now < self.until),
                        seconds=max(0, int(job.deadline - now + .99)) if job else 0)

    def _finish(self, job, message, *, outline=None):
        next_queued = ""
        run_log_payload = None
        with self.lock:
            if job is not self.request:
                return
            self._stop_bg_listener()
            self.discard_capture()
            self.request = None
            self.followup_until = 0.
            keep_continuous = bool(
                self.assistant.live
                and not job.timed_followup
                and not job.cancelled.is_set()
                and self.continuous_listening_enabled()
                and self.phase != "listening"
            )
            if (job.timed_followup or (self.phase == "listening" and not job.released)
                    or (self.phase == "recognizing" and not keep_continuous)):
                self.assistant.live = False
            self.listen_after = self.clock() + .45
            spoke = job.voice and job.answer_kind in ("reply", "question") and not job.cancelled.is_set()
            if self.ask_only and job.ask_only:
                self.ask_notice = ("" if job.cancelled.is_set() or job.answer_kind in ("reply", "question")
                                   else scrub(message)[:200])
            if self.guide and job.guide is self.guide and job.answer_kind != "guide":
                self.guide.notice = scrub(message)[:160]
            if (job.voice and job.answer_kind == "guide" and self.guide
                    and self.host.settings.get("assistant_speak_replies") is True):
                self.speaker.speak(self.guide.text, automatic=True)
            if (spoke and self.host.settings.get("assistant_speak_replies") is True
                    and self.assistant.enabled and self.host.client_enabled):
                self.speaker.speak(self.conversation.last_reply, automatic=True)
            if spoke and not self.assistant.live and self._allow_followup():
                self.assistant.live = True
                self.followup_until = self.listen_after + FOLLOWUP_SECONDS
            self.rect, self.panel = outline, None
            self.batch_step = 0
            self.batch_total = 0
            self.batch_label = ""
            self.outline_target = job.target
            self.phase, self.message = "result", message
            self.until = self.clock() + (10 if job.task else 5 if self.assistant.enabled else 4 if outline else 3)
            duration = max(0, round(1000 * (self.clock() - (job.released or job.started))))
            trace = getattr(job.task, "trace", None)
            if trace is not None:
                result_kind = job.answer_kind
                if job.cancelled.is_set() and result_kind != "paused":
                    result_kind = "cancelled"
                self._last_task_report = trace.report(
                    result=result_kind, total_ms=duration,
                    recoveries=job.task.recoveries, refreshes=job.task.refreshes,
                )
                self._recent_runs.appendleft(
                    trace.recent_entry(
                        result=result_kind, total_ms=duration,
                        recoveries=job.task.recoveries, refreshes=job.task.refreshes,
                    )
                )
                run_log = getattr(job.task, "run_log", None)
                if run_log is not None:
                    run_log_payload = (
                        run_log,
                        result_kind or ("error" if "stopped" in message.casefold() else "done"),
                        self.task_detail,
                        message if (job.cancelled.is_set() or result_kind in ("paused", "cancelled", "question", "unverified", "")) else "",
                        duration,
                        int(getattr(job.task, "_failover_count", 0)),
                        len(self._queued_prompts),
                    )
            if len(job.steps) > 1:
                message = f"{job.sent}/{len(job.steps)} shortcuts sent · " + message
                self.message = message
                self.title = "Plan complete" if job.confirmed == len(job.steps) else "Plan stopped" if job.sent else "Plan"
            if trace is not None:
                activity = "Ask only" if job.task.ask_only else "Guide" if job.task.guide else "Desktop task"
            else:
                activity = ("Plan" if len(job.steps) > 1 else job.intent.action.capitalize() if job.intent
                            else "Voice" if job.voice else "Typed")
            self.history.appendleft(dict(action=activity,
                                         route=job.route, result=message, elapsed=duration,
                                         app=job.target.app if job.target else ""))
            # Keep spoken control labels out of the history and logs.
            if not job.intent or job.intent.label:
                self.title = job.intent.action.capitalize() if job.intent else "Command"
            if (not job.cancelled.is_set() and self._queued_prompts
                    and self.enabled and self.assistant.enabled and self.host.client_enabled):
                next_queued = self._queued_prompts.popleft()
        if run_log_payload is not None:
            builder, final_res, final_ev, pause_r, total_ms, failovers, q_cnt = run_log_payload
            try:
                builder.flush(
                    final_result=final_res,
                    final_evidence=final_ev,
                    pause_reason=pause_r,
                    total_ms=total_ms,
                    failovers=failovers,
                    queued_count=q_cnt,
                    log_path=getattr(self, "agent_log_path", None),
                )
            except Exception:
                pass
        if next_queued:
            threading.Thread(
                target=self._launch_queued_prompt,
                args=(next_queued,),
                daemon=True,
                name="CtrlSpeakQueueStart",
            ).start()

    def cancel(self, message="Cancelled", *, preserve_pause=True):
        with self.lock:
            self._resume_live_after_dictation = False
            self._stop_bg_listener()
            self.ask_notice = ""
            if self.ask_only:
                preserve_pause = False
            if self.guide:
                preserve_pause = False
                self.guide = None
            self.speaker.stop()
            self.discard_capture()
            self.assistant.live = False
            self.followup_until = 0.
            self.assistant.clear_numbers()
            self.clear_annotations()
            self.batch_step = 0
            self.batch_total = 0
            self.batch_label = ""
            self.elevated_notice = ""
            job = self.request
            if not job:
                self.heard = self.task_detail = ""
                self.conversation.clear()
                self.until = 0
                self.rect = None
                return False
            pause_steer = bool(
                preserve_pause
                and self.assistant.enabled
                and job.task is not None
                and getattr(job.task, "autonomous", False)
            )
            if pause_steer:
                pause_note = "Task paused · Continue or steer with your next message."
                self.record_conversation(
                    goal=job.task.goal,
                    kind="paused",
                    reply=pause_note,
                    steps=job.task.history,
                )
                self.task_detail = pause_note
            else:
                self.heard = self.task_detail = ""
                self.conversation.clear()
            job.cancelled.set()
            job.stop.set()
            if self.phase in ("running", "aiming"):
                message = "Stopped · Check the app before trying again."
            elif pause_steer and message == "Cancelled":
                message = "Paused · Continue or steer in the Agent Bar"
            self._finish(job, message)
            return True

    def _spawn(self, job, handler):
        self.worker = threading.Thread(target=self._work, args=(job, handler),
                                       daemon=True, name="CtrlSpeakCommand")
        try:
            self.worker.start()
        except RuntimeError:
            self._finish(job, "Could not start command processing.")

    def _work(self, job, handler):
        try:
            handler(job)
        except Unavailable as error:
            self._finish(job, str(error))
        except Exception as error:
            log.warning("Command stopped in %s [%s]", self.phase, type(error).__name__)
            reason = {"listening": "Microphone failed. Check System → Audio input.",
                      "recognizing": "Speech recognition failed. Check Routing.",
                      "checking": "Could not inspect the app. Try Show numbers.",
                      "aiming": "Could not activate the selected control."}
            self._finish(job, reason.get(self.phase, "Command interrupted. Try again."))

    def listen(self):
        if self.speaker.active:
            self.pause_listening()
        owner = getattr(self.host, "_dictation_controller", None)
        if owner and owner.listen_hands_free():
            return
        with self.lock:
            if not self.busy():
                self.message = "Microphone unavailable. Check the client and audio input."
                self.phase, self.until = "result", self.clock()+5

    def run_text(self, text, *, require_guide=None, refresh_hint=False):
        """Use the same target resolution and execution as recognized speech."""
        with self.host._transcription_state_lock:
            if self.host.is_transcription_busy():
                return False
            with self.lock:
                if (not self.enabled or not self.assistant.enabled or self.busy() or
                        not self.host.client_enabled or not text.strip() or len(text) > 600):
                    return False
                if require_guide is not None and self.guide is not require_guide:
                    return False
                if require_guide is None:
                    clean_prompt = text.strip()[:600]
                    if not self._prompt_history or self._prompt_history[-1] != clean_prompt:
                        self._prompt_history.append(clean_prompt)
                    self._last_user_prompt = clean_prompt
                # A typed answer in the short gap before a mic restart always wins.
                self.pause_listening()
                self.serial += 1
                self.elevated_notice = ""
                self.batch_step = self.batch_total = 0
                self.batch_label = ""
                job = self.request = Request(self.serial, self.clock(), self.desktop.foreground(), route="Typed",
                                             guide=self.guide, refresh_hint=refresh_hint, ask_only=self.ask_only)
                self.phase, self.title, self.message = "checking", "Finding the target", ""
                self._spawn(job, lambda request: self.propose(request, text))
                return True

    def start(self, *, continuing=False):
        prefetch_target = None
        with self.lock:
            if not self.enabled or self.busy() or not self.host.client_enabled:
                return False
            if continuing and not self.assistant.live:
                return False
            self.speaker.stop()
            if self.followup_until:
                if not continuing:
                    self.pause_listening()
                elif not self._allow_followup() or self.clock() >= self.followup_until:
                    self.pause_listening()
                    return False
            self.serial += 1
            self.elevated_notice = ""
            self.batch_step = self.batch_total = 0
            self.batch_label = ""
            job = self.request = Request(self.serial, self.clock(), self.desktop.foreground(),
                                         voice=True, timed_followup=bool(self.followup_until), guide=self.guide,
                                         ask_only=self.ask_only)
            self.rect = self.panel = None
            self.phase, self.title = "listening", "Listening for a command"
            if self.assistant.enabled:
                self.message = "Hands-free · Esc pauses" if continuing else "Release to act · Tap for hands-free"
                if job.ask_only or job.guide:
                    self.message = "Release to ask · You control the screen"
                if job.timed_followup:
                    self.message = "Speak now or choose Type"
                if (not job.timed_followup and not job.guide and not job.ask_only
                        and self.assistant.tasks and self._route_uses_full_desktop(self.effective_agent_route())):
                    prefetch_target = job.target
            else:
                self.message = "Release " + self.key.upper() + " to preview  ·  Esc cancels"
            self._spawn(job, self._listen)
        if prefetch_target is not None:
            try:
                from utils import task_desktop
                task_desktop.prefetch_desktop(prefetch_target, **task_desktop.overview_options(self))
            except Exception:
                pass
        return True

    def release(self):
        with self.lock:
            job = self.request
            if job and self.phase == "listening" and not job.timed_followup:
                job.released = self.clock()
                if self.assistant.enabled and job.released - job.started < .23:
                    job.released = 0
                    self.assistant.live = True
                    self.message = "Hands-free · Esc pauses"
                    return
                if job.released - job.started < .2 or job.released - job.started > 10:
                    self.cancel("Hold the key for 0.2 to 10 seconds.")
                    return
                self.phase, self.title, self.message = "recognizing", "Recognizing command", "Esc cancels"
                job.stop.set()

    def _listen(self, job):
        # Automatic follow-ups already wait in poll(). Manual Listen and the
        # command hotkey can interrupt SAPI between polls. Never record its tail.
        if not self.speaker.wait_for_quiet(job.stop):
            self._finish(job, "Mic stayed off. Wait for speech to finish and try again.")
            return
        if job.cancelled.is_set() or job.stop.is_set():
            self._finish(job, "Recording stopped. No audio submitted.")
            return
        path = self.host.create_recording_file_path()
        try:
            if job.cancelled.is_set():
                return
            self.host._set_pyaudio_capture_pending(True)
            try:
                if self.assistant.enabled:
                    from utils.freefall.vad import EnergyVAD, rms_dbfs
                    vad = EnergyVAD(rate=self.host.RATE, max_utterance_s=25)
                    cal_target = max(1, int(self.host.RATE * 0.15))
                    cal_samples = 0
                    cal_dbs = []
                    cal_chunks = []
                    calibrated = False

                    def listen_chunk(chunk):
                        for event in vad.feed(chunk, emit_speech=False):
                            with self.lock:
                                if not self._current(job) or job.stop.is_set():
                                    return None
                                if job.timed_followup and (not self._allow_followup() or (
                                        not job.speaking and self.clock() >= self.followup_until)):
                                    self.pause_listening()
                                    return None
                                if event.kind == "start":
                                    job.speaking = True
                                elif event.kind == "end":
                                    job.released = self.clock()
                                    if job.timed_followup:
                                        self.followup_until = 0.
                                        self.assistant.live = False
                                    self.phase, self.title, self.message = "recognizing", "Transcribing…", "Esc pauses"
                                    return event.pcm
                        return None

                    def endpoint(chunk):
                        nonlocal cal_samples, calibrated
                        db = rms_dbfs(chunk)
                        self.level = min(1., max(0., (db + 52) / 40))
                        if self.assistant.live and not job.stop.is_set():
                            if not calibrated:
                                cal_dbs.append(db)
                                cal_chunks.append(chunk)
                                cal_samples += len(chunk) // 2
                                if cal_samples < cal_target:
                                    return None
                                calibrated = True
                                floor = min(cal_dbs) if cal_dbs else -60.0
                                spread = (max(cal_dbs) - floor) if cal_dbs else 0.0
                                if spread <= 4.0 and floor <= -24.0:
                                    # Steady ambient/fan hum: calibrate noise floor directly.
                                    vad.noise_db = max(-65.0, min(-24.0, floor))
                                else:
                                    vad.noise_db = max(-65.0, min(-34.0, floor))
                                # If speech was already underway during calibration,
                                # replay those initial chunks so the first syllable is not clipped.
                                if floor > -24.0 or spread >= vad.margin_db:
                                    for prior in cal_chunks:
                                        pcm = listen_chunk(prior)
                                        if pcm:
                                            return pcm
                                cal_chunks.clear()
                                return None
                            return listen_chunk(chunk)
                        return None

                    self.host.record_audio(path, job.stop, endpoint=endpoint)
                else:
                    self.host.record_audio(path, job.stop)
            finally:
                self.host._set_pyaudio_capture_pending(False)
            if job.cancelled.is_set() or not job.released:
                self._finish(job, "Recording stopped. No audio submitted.")
                return
            if Path(path).stat().st_size < 128:
                raise Unavailable("No audio captured. Try holding the key longer.")
            text, job.route = recognize(path, job.cancelled, self.host)
        finally:
            self.host.cleanup_recording_file(path)
        self.propose(job, text)

    def _same_window(self, target):
        live = self.desktop.foreground()
        if live == target:
            return True
        return bool(self.assistant.enabled and live and target and
                    (live.hwnd, live.pid) == (target.hwnd, target.pid))

    def _current(self, job):
        task = getattr(job, "task", None)
        own_pid = os.getpid()
        if job.changing_window:
            same_focus = True
        elif task and getattr(task, "full_desktop", False):
            # In autonomous full-desktop mode, rely on explicit takeover hooks
            # (Esc, physical keyboard/mouse, job.cancelled) and per-action guards
            # rather than aborting when Agent Bar hands focus back or a window
            # transiently recreates its HWND during fullscreen transitions.
            if job.target is None or getattr(job.target, "pid", None) == own_pid:
                same_focus = True
            else:
                live = self.desktop.foreground()
                same_focus = (
                    live is None
                    or live == job.target
                    or getattr(live, "pid", None) == getattr(job.target, "pid", None)
                )
        elif (self.assistant.enabled and self.assistant.tasks
              and (job.target is None or getattr(job.target, "pid", None) == own_pid)):
            same_focus = True
        else:
            same_focus = self._same_window(job.target)
        return (self.request is job and not job.cancelled.is_set() and self.enabled
                and self.clock() - job.started < 180
                and (not job.deadline or self.clock() < job.deadline)
                and self.host.client_enabled and same_focus)

    def _select(self, job, text):
        """Parse locally first. Only explicit assistance prefixes cross the network."""
        direct = parse(text)
        if direct:
            return direct
        words = phrase(text)
        prefix, _, goal = words.partition(" ")
        if prefix == "run":
            job.steps = self.workflows.lookup(text)
            job.source = "Saved"
            return Intent(job.steps[0])
        if prefix != "find":
            job.steps = local_steps(goal if prefix in ("assist", "plan") else text)
            if job.steps:
                job.source = "Local"
                return Intent(job.steps[0])
        if prefix not in ("assist", "find", "plan") or not safe_goal(goal):
            return None
        if not job.target:
            raise Unavailable("Use a supported window.")

        def valid():
            return self._current(job)

        if prefix == "find":
            if not self.read:
                raise Unavailable("Enable local highlighting first.")
            items = self.desktop.visible_controls(job.target)
            if any(normalized(x["name"]) == goal for x in items):
                return Intent("highlight", goal)
            if not self.decision.labels:
                raise Unavailable("No exact match. Decision 2 label sharing is off.")
        elif job.target.app not in ("Chrome", "Edge", "Firefox"):
            raise Unavailable("Use a supported browser for navigation.")
        if self.decision.enabled:
            with self.lock:
                if not valid():
                    return None
                self.phase, self.message = "checking", "Choosing with Decision 2…"
                job.route += " · Decision 2"
                job.source = "Decision 2"
            if prefix == "find":
                return Intent("highlight", self.decision.target(goal, items, valid))
            option = self.decision.action(goal, valid, allow_plan=prefix == "plan")
            if option != "plan":
                return Intent(option)
        elif prefix != "plan":
            raise Unavailable("Decision 2 is off. Use a local command.")
        if prefix != "plan" or not self.planner:
            raise Unavailable("Enable Helium or use steps separated by “then”.")
        with self.lock:
            if not valid():
                return None
            job.route += " · Helium"
            job.source = "Helium"
            self.phase, self.message = "checking", "Planning in Antigravity…"
        job.steps = command_planner.checked_steps(command_planner.plan(self.planner, goal, valid))
        return Intent(job.steps[0])

    def propose(self, job, text):
        if not self._current(job):
            self._finish(job, "Target changed. No action taken.")
            return
        if self.assistant.enabled:
            with self.lock:
                if not self._current(job):
                    return
                self.task_detail = ""
                self.heard = scrub(" ".join(text.split()))[:110]
        if not text.strip():
            self._finish(job, "No speech recognized. Check System → Audio input and try again.")
            return
        if self.assistant.handle(job, text):
            return
        if job.ask_only or self.ask_only or job.guide:
            raise Unavailable("Read-only request interrupted. No input sent.")
        intent = self._select(job, text)
        with self.lock:
            if not self._current(job):
                self._finish(job, "Window changed. No action taken.")
                return
            job.intent = intent
            if not intent:
                self._finish(job, "Try “Minimize this window” or “Click File in Notepad”." if self.assistant.enabled
                             else "No match · Try a supported browser command.")
                return
            self.title = intent.title
            if intent.label and not self.read:
                self._finish(job, "Preview only · Read-only highlighting is off.")
                return
            if not intent.label and not self.actions:
                detail = " → ".join(job.steps) if len(job.steps) > 1 else "No input sent."
                self._finish(job, "Preview only · " + detail)
                return
            if not job.target:
                self._finish(job, "Unsupported window. No action taken.")
                return
            self.phase, self.message = "checking", "Checking " + job.target.app + " locally…"
        evidence = self.desktop.inspect(job.target, intent)
        if self.assistant.enabled and not intent.label and not job.steps:
            job.evidence = evidence
            self._execute(job)
            return
        with self.lock:
            if not self._current(job):
                self._finish(job, "Window changed. Try again.")
            elif intent.label:
                self._finish(job, "One exact match · Read only", outline=evidence)
            else:
                self._review(job, evidence)

    def _review(self, job, evidence):
        job.evidence = evidence
        job.deadline = self.clock() + TIMEOUT
        count = len(job.steps)
        self.title = job.intent.title
        if count > 1:
            self.title = f"{job.index+1} of {count} · " + self.title
        self.phase, self.message = "review", job.target.app + "  ·  " + job.route

    def approve(self, number):
        with self.lock:
            job = self.request
            if (not job or self.phase not in ("review", "verify") or number != job.number
                    or not self.actions or not job.intent or job.intent.label):
                return False
            if not self._current(job):
                self.cancel("Expired or changed target. No input sent.")
                return False
            if job.task:
                return job.task.approve()
            handler = self._advance if self.phase == "verify" else self._execute
            self.phase, self.message = "running", "Rechecking " + job.target.app + "…"
            self.panel = None
            self._spawn(job, handler)
            return True

    def _renew(self, job):
        self.serial += 1
        job.number = self.serial
        job.deadline = self.clock() + TIMEOUT

    def _execute(self, job):
        result = self.desktop.execute(job.target, job.intent, job.evidence,
                                      lambda: self.actions and self._current(job))
        with self.lock:
            if job is not self.request:
                return
            job.sent += 1
            if len(job.steps) < 2:
                self._finish(job, result)
                return
            if not self._current(job):
                self._finish(job, "Interrupted. Check the browser.")
                return
            if not job.intent.action.endswith(" tab"):
                self._renew(job)
                self.phase, self.title = "verify", "Check the result"
                self.message = job.intent.title + " was sent. Continue only if it worked."
                return
            if not result.startswith("Verified"):
                self._finish(job, "Tab change unverified. No retry.")
                return
        self._advance(job)

    def _advance(self, job):
        # The next step is only a proposal, with a new ticket and new evidence.
        if not self._current(job):
            self._finish(job, "Plan interrupted.")
            return
        final = job.index + 1 == len(job.steps)
        intent = job.intent if final else Intent(job.steps[job.index+1])
        evidence = self.desktop.inspect(job.target, intent)
        if not same_context(job.evidence, evidence, job.intent.action):
            self._finish(job, "Browser context changed. No further shortcuts.")
            return
        with self.lock:
            if not self._current(job):
                self._finish(job, "Expired or interrupted.")
                return
            job.confirmed += 1
            if final:
                self._finish(job, "All steps checked. No more input.")
                return
            job.index += 1
            job.intent = intent
            self._renew(job)
            self._review(job, evidence)

    def poll(self, healthy=True):
        self._check_anchors()
        with self.lock:
            if not healthy or not self.host.client_enabled:
                self.speaker.stop()
            # Do not send our own output to the speech route. The reply timer
            # starts after playback and the short speaker echo tail.
            if self.speaker.guarded and self.assistant.live and not self.request:
                self.listen_after = self.clock() + .12
                if self.followup_until:
                    self.followup_until = self.listen_after + FOLLOWUP_SECONDS
            if self.followup_until and (not healthy or not self._allow_followup() or (
                    self.clock() >= self.followup_until and not (self.request and self.request.speaking))):
                self.pause_listening()
            if self.guide and not self.request and self.clock() - self.guide.updated >= GUIDE_TTL:
                self.clear_conversation()
            if self.annotations and self.annotations_until and self.clock() >= self.annotations_until:
                self.clear_annotations(keep_pinned=True)
            if self.assistant.badges and (not healthy or self.clock() >= self.assistant.expires or
                                          not self._same_window(self.assistant.badge_window)):
                self.assistant.clear_numbers()
            job = self.request
            if self.conversation.active():
                self._expire_conversation(self.effective_task_provider())
                job = self.request
            if self.clock() >= self.until and (not job or self.phase == "listening"):
                self.heard = ""
                if not self.conversation.persistent():
                    self.task_detail = ""
                    self.elevated_notice = ""
            if not job:
                if self.rect and (self.clock() >= self.until or
                                  self.desktop.foreground() != self.outline_target):
                    self.cancel()
                return
            if job.delivered and not job.task:
                return
            age = self.clock() - job.started
            if not healthy or not self._current(job) or age > 180:
                self.cancel("Expired or interrupted. Try again.")
            elif self.phase == "listening" and self.assistant.live and age >= 90:
                if (self.continuous_listening_enabled() and not job.timed_followup
                        and (not job.speaking or age >= 115)):
                    self._recycle_listening(job)
                elif not (self.continuous_listening_enabled() and not job.timed_followup and job.speaking):
                    self.cancel("Hands-free paused after inactivity.")
            elif self.phase == "listening" and not self.assistant.live and age >= 10:
                self.cancel("Recording limit reached. No audio submitted.")

    def mouse(self, x, y, left):
        with self.lock:
            if (self.request and self.request.delivered and (
                    left or self.request.task
                    or (self.request.intent and self.request.intent.action == "right click"))):
                a,b = self.request.delivered
                if abs(a-x) <= 2 and abs(b-y) <= 2:
                    return
            if self.panel and self.phase in ("review", "verify", "choose") and left:
                a, b, w, h = self.panel
                if a <= x < a+w and b <= y < b+h:
                    return
            self.cancel()
