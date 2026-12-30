# CtrlSpeak architecture and code map

The desktop, gateway, Ubuntu worker and Nova helper share a release version.
They are separate roles. The desktop GUI updater replaces only the installed
desktop executable; the release workflow coordinates server-side selectors.

## Desktop

| Area | Ownership |
| --- | --- |
| Startup and settings | [main.py](../main.py) parses maintenance arguments and pins backend config; [config_paths.py](../utils/config_paths.py) owns per-user paths, settings migration, and logging. [credential_store.py](../utils/credential_store.py) handles the native Windows vault. |
| Capture lifecycle | [system.py](../utils/system.py) owns the listener, PortAudio arbitration, recording/transcription lifecycle, tray and shutdown. [hotkeys.py](../utils/hotkeys.py) adapts platform key events. |
| Dictation modes | [dictation_modes.py](../utils/dictation_modes.py) recognizes gestures. [dictation_integration.py](../utils/dictation_integration.py) wires the controller to desktop owners. [dictation_runtime.py](../utils/dictation_runtime.py) owns continuous-session audio, queued results, mute and delivery guards. |
| Presentation | [gui.py](../utils/gui.py) owns the main-thread Qt lifecycle and management dispatch. [qt_bridge.py](../utils/qt_bridge.py) exposes the existing controllers to the [Aurora QML interface](../ui/aurora), [qt_overlay.py](../utils/qt_overlay.py) owns the floating capsules, and [ui_state.py](../utils/ui_state.py) remains the display model. The Guide is a simulation separate from input handling. |
| Audio feedback | [audio_cues.py](../utils/audio_cues.py) synthesizes bounded finite cues; playback goes through the native sink. PortAudio remains the capture and input-enumeration path, not the processing cue player. |
| Transcription | [transcription_backend.py](../utils/transcription_backend.py) selects embedded or remote at runtime. [models.py](../utils/models.py) owns downloaded local Whisper models/CUDA. [cancellable_http.py](../utils/cancellable_http.py) handles cancellable remote requests; [recording_recovery.py](../utils/recording_recovery.py) bounds explicit retry audio. |
| Text delivery | [dictation_text.py](../utils/dictation_text.py) prepares safe insertion text; [winio.py](../utils/winio.py) lazily selects the [Windows](../utils/windows_input.py) or [X11](../utils/linux_input.py) adapter. [feedback_capture.py](../utils/feedback_capture.py) observes user edits; [transcript_audit.py](../utils/transcript_audit.py) is private and may contain text. |
| Signed updates | [update_manager.py](../utils/update_manager.py) verifies manifests/downloads; [binary_delta.py](../utils/binary_delta.py) reconstructs exact targets; [update_helper.py](../utils/update_helper.py) owns restart, health and rollback. |

Aurora Glass is the desktop interface. PySide6
hosts Qt Quick on the main thread; QML renders state and sends deliberate
actions through the bridge. Capture, Guide, Transcription, Routing, Corrections,
Updates and System remain accessible from the sidebar. No second Tk management
window is used as a fallback.

The capture engine, platform hooks, Windows power monitor and signed updater
remain Python owners of their existing lifecycles. Background results return
through queued GUI dispatch with stale-generation checks. Embedded LAN
discovery and local models remain separate from the Remote API gateway. The
isolated withdrawn Tk/X11 clipboard fallback remains an input-adapter detail;
it does not own the control centre or overlay.

## Commands

[Commands](V0.15.0_COMMANDS.md) reuse the recorder and speech backend through a separate session owner in utils/voice_commands.py. utils/command_intents.py parses completed raw utterances. No command goes to dictation injection. Only a current review ticket can reach the six shortcuts in utils/command_desktop.py. Qt owns the review panel and passive outline. The exercise field cannot create a ticket.

Desktop assistant requests resolve applications by process, window title and display. `utils/desktop_windows.py` enumerates desktop windows and monitor work areas, checks the window identity again before acting, and verifies placement. A named control request binds to its selected window before looking for controls. Only an intentional window operation may change focus during a request.

In screen assistant mode, utils/screen_assistant.py uses Windows UI Automation, then local OCR or separately enabled Gemini vision. The bundled ScreenReader helper caches a Windows accessibility tree with group names, states and activation patterns. For a native invocation it re-resolves and checks the chosen control. Pointer input remains available for controls without native actions. Python reads state back, checks scroll movement locally and re-resolves the second control after confirmed navigation. Numbered choices live in memory for at most 20 seconds. Only badge coordinates reach the transparent Qt windows. Qt owns the floating controls and cursor animation. Hands-free segmentation uses the Freefall energy detector. See [third-party credits](../packaging/THIRD_PARTY_NOTICES.md).

On Windows, the optional Decision 2 credential and limit share a dedicated Windows Credential Manager entry. The UI reads saved status at startup and the selector receives the key when the user enables Commands. Permissions for label sharing and Helium remain session scoped. The CLI runs by absolute path, with its own login and a filtered environment.

### Desktop Agent AI Routing (`v0.16.0`)

Desktop Agent planning is cleanly separated from Dictation/STT routing (`settings/RoutingPage.qml`, `utils/transcription_backend.py`) and governed by five dedicated modules:

- **`utils/agent_routing.py`:** Defines 5 independent selectable routes (`openai_sub`, `antigravity_sub`, `gemini_free`, `gemini_paid`, `openai_paid`), curated per-route models, `auto` (ranked priority failover) vs `pinned` modes, and strict billing protection defaults (`gemini_paid` and `openai_paid` default to `enabled=False`, `paid_opt_in=False`, `allow_paid_fallback=False`).
- **`utils/route_health.py`:** Classifies provider failures into transient `rate_limited` (HTTP `429` RPM/TPM/5xx/timeout → temporary `15–300s` auto-recovering cooldown without assuming credits are depleted), `credit_exhausted` (`insufficient_quota`, `billing_hard_limit_reached`, `BILLING_DISABLED`), `quota_exhausted` (subscription reset window), `budget_reached` (local pre-flight promotional credit + self-funded spending-cap guard), `auth_failed`, and `unavailable`. Persists content-free spend/token counters in `agent-spend.sqlite3`.
- **`utils/credential_store.py`:** Stores 3 isolated Desktop Agent API keys (`CtrlSpeak/Agent/GeminiFree/APIKey`, `CtrlSpeak/Agent/GeminiPaid/APIKey`, `CtrlSpeak/Agent/OpenAIPaid/APIKey`) separate from Dictation STT (`CtrlSpeak/OpenAI/APIKey`) and legacy Decision 2 (`CtrlSpeak/Gemini/Decision2`), with cross-provider prefix validation and explicit user-triggered copy/import helpers.
- **`utils/task_codex.py` & `utils/task_gemini.py` & `utils/command_planner.py`:** `task_codex.py` runs `codex exec` strictly read-only with shell/apps/multi-agent/web-search disabled, all `*_API_KEY` env vars stripped, and a JSONL tool-event rejection guard. `command_planner.py` supports selectable Antigravity models and read-only `agy usage` quota probing while rejecting executed tool/subagent steps. `task_gemini.py` routes directly to Gemini `v1beta` with independent Free and Paid project keys.
- **Anti-Duplicate-Action Failover (`utils/desktop_tasks.py`):** Ranked failover runs strictly inside `Runner._plan_with_failover()` **before** any input is dispatched for a turn, locks out once `act()`/`_run_batch()` starts so no click, keystroke, or shortcut can ever duplicate, re-observes across vision ↔ controls-only transitions, and preserves Ask-only and Guide-only read-only guarantees.
- **Aurora Glass UI (`ui/aurora/AgentRoutingPanel.qml`, `CommandsPage.qml`, `AssistantDock.qml`, `TaskActivity.qml`):** Renders the **AI Providers** tab (priority order, enable toggles, model selectors, isolated key management, paid opt-in/promo budgets, cooldowns, CLI quotas, and fallback banner) plus the Agent Bar 5-route quick-switcher and failover chip.

## Remote transcription

- [Service entry point](../server/whisper_transcription/app/main.py) validates
  and dispatches API requests. The gateway owns [auth](../server/whisper_transcription/app/auth.py),
  [routing](../server/whisper_transcription/app/providers.py),
  [admission](../server/whisper_transcription/app/admission.py), and the
  [correction store](../server/whisper_transcription/app/corrections.py).
- The Ubuntu worker handles CUDA inference and optional
  [S1 normalization](../server/whisper_transcription/app/normalization.py).
  S1 is not gateway CPU inference and cannot run on OpenAI/Tiny results.
- [Audio transport](../server/whisper_transcription/app/audio_transport.py)
  is shared with the desktop and external helper. FLAC preserves PCM; the
  gateway forwards compressed bytes where supported. Keep WAV compatibility.
- [The Nova command helper](../server/whisper_transcription/scripts/hermes-stt-api)
  uses a separate environment and calls the gateway. It is not part of Hermes
  source and does not own Telegram echo behavior.

Do not remove old API fields, SQLite migrations, exact overrides, auth modes,
LAN compatibility, or full-download/rollback paths on the strength of a static
usage count. Those have consumers outside the current desktop code. Maintain
the [API contract](API.md) and [ground rules](PROJECT_GROUND_RULES.md).

## Release and verification

[The standard spec](../packaging/CtrlSpeak_v0.7.spec) has a historical filename
but builds the current version. The [test workflow](../.github/workflows/test.yml)
runs Windows and Linux; [the release workflow](../.github/workflows/release.yml)
tests native builds, verifies signed assets and deploys reviewed Git revisions.
Deployment tooling lives in [deploy_fleet.py](../scripts/deploy_fleet.py) and
[deploy_host.py](../scripts/deploy_host.py). Stable tags, not a mutable branch
checkout, identify deployed code. Secrets, models, settings, installed binaries
and production SQLite are not source files.

See the [0.9.0 release record](V0.9.0_RELEASE.md) for verification evidence.
