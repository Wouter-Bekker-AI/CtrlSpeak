# Changelog

CtrlSpeak follows semantic versioning. Published binaries are immutable; a
consumed release is corrected by a newer patch rather than by moving its tag or
replacing its assets.

## 0.16.7 — 2027-01-02

- **Rename `Commands` → `Assistant` & Add 3-Option Action Approvals (`ui/aurora/Main.qml`, `ui/aurora/TrayPanel.qml`, `ui/aurora/CommandsPage.qml`, `utils/config_paths.py`, `utils/desktop_tasks.py`, `utils/qt_bridge.py`):** Renamed the visible sidebar tab and tray shortcut to **Assistant** (preserving internal routing); added persisted `assistant_approval_mode` (**No approval**, **Dangerous only**, **Every action**) so users can run straight through without approval popups, review only dangerous actions, or approve every step individually while keeping credential-leak guards and `Esc` stop intact.
- **Bulletproof Startup Auto-Arm & Default `All screens` Gemini Scope (`utils/qt_bridge.py`, `utils/config_paths.py`, `utils/voice_commands.py`):** Auto-arms Autonomous tasks once async provider probing finishes even if Assistant enabled early (while honoring explicit user OFF toggles), logs a 1-line startup diagnostic to `ctrlspeak.log`, and persists `assistant_gemini_scope` defaulting to **All screens**.
- **Listen While Working & Queue Next Spoken Request (`utils/voice_commands.py`, `utils/command_panel.py`, `ui/aurora/AssistantDock.qml`):** Runs a background queuing VAD listener while a task is running so users can speak their next task into a FIFO queue (shown as a sleek **Queued (N)** chip with 1-click **Clear** on the Agent Bar and auto-launched on completion) or say *"stop"* / *"cancel"* / *"pause"* to halt immediately, while keeping snapshots and diagnostics content-free and yielding cleanly to dictation.
- **Always-Visible Aurora Glass Arrow Cursor, Lightbox/Save-As Fixes & Rotating Local Run Log (`ui/aurora/AssistantCursor.qml`, `utils/command_panel.py`, `utils/desktop_tasks.py`, `utils/agent_log.py`, `packaging/CtrlSpeak_v0.7.spec`):** Upgraded the visual pointer to a white-haloed Aurora Glass arrow with animated click ripples triggered on every move, click, drag, and UIA control press; added high-delta lightbox/enlarged-image completion checks and same-PID `#32770` Save As modal support; and added a scrubbed, 5 MB auto-rotating local JSONL agent run log (`%APPDATA%\CtrlSpeak\agent-runs.jsonl`).
- [Update instructions and details](docs/release-notes/v0.16.7.md)

## 0.16.6 — 2027-01-02

- **Eliminate Bogus Review Popups on Non-`.com` Public Sites (`utils/desktop_tasks.py`):** Expanded spoken public-site auto-approval in `review_needed()` beyond `.com` to clean public TLDs (`.org`, `.net`, `.io`, `.ai`, `.dev`, `.edu`, `.gov`, `.app`, `.co`, `.wiki`, common country TLDs) and harmless `www.`/`en.`/`m.` subdomains for both `open` and `type` URL actions while preserving all credential, IP/port, query/path, unrelated-domain, and consequential-action review gates.
- **Faster 1-Turn Browser Navigation & Codex CLI (`utils/desktop_tasks.py`, `utils/task_codex.py`, `utils/task_openai.py`, `utils/task_model.py`, `utils/task_desktop.py`):** Added `0.15s` post-`ctrl+t` focus settle and interruptible `1.0s` post-navigation settle for `ctrl+t`/`ctrl+l`/`alt+d` + `type` + `enter` batches; added 1-turn new-tab guidance (`PROMPT_CACHE_KEY` bumped to `v12`); cached static schema JSON per process, tuned 4:2:0 JPEG encoding, and switched Codex `quick` pace to native `--effort none` (`balanced`: `low`); and tightened fail-closed quoted/location completion corroboration.
- **Fix Startup Race & Always-Ready Zero-Click Boot (`utils/config_paths.py`, `utils/voice_commands.py`, `utils/qt_bridge.py`, `utils/qt_gui.py`, `utils/dictation_integration.py`):** Persisted `assistant_autonomous_tasks` (default `True`) and `assistant_start_listening` (default `True`); fixed saved Helium reconnect so `set_planner()` never wipes `assistant.tasks` or `assistant.live` when another route is ready and Auto mode never replays stale `task_provider="helium"`; silently bootstrapped `AuroraBridge` + passive floating Agent Bar on startup with zero clicks; kept hands-free listening alive across task completions and 90-second idle recycles while cleanly yielding to and resuming after dictation.
- **Always-Visible Agent Bar & Listening Controls (`utils/command_panel.py`, `ui/aurora/CommandsPage.qml`, `ui/aurora/AssistantDock.qml`):** Narrowed `HIDE_DOCK_PHASES` to `{"aiming"}` so the Agent Bar never disappears on review/verify/choose/pause/result, prevented review cards from overlapping the Agent Bar, added **Open Agent Bar & listen on startup** in **Commands**, and added a clear **Pause mic** / **Listen** control on the Agent Bar.
- [Update instructions and details](docs/release-notes/v0.16.6.md)

## 0.16.5 — 2027-01-01

- Gemini Free, Gemini Paid and legacy Decision 2 task planning now respect the session’s **Text only**, **Active window** or **All screens** choice, including after failover.
- Paid requests require working spend tracking before sending. CtrlSpeak records reported usage even if a task stops or the response fails validation. Unresolved charges pause further requests on that route.
- Task completion checks bind identifiers and states to the same visible result and reject conflicting or negated evidence.
- **Check** reads Gemini model details. **Test live** sends a short text-only request. Gemini Free requires a project-tier confirmation tied to the key. Neither check can establish Google billing status.
- [Update instructions and details](docs/release-notes/v0.16.5.md)

## 0.16.4 — 2026-12-31

- **Lightweight-Model Agent Resilience (`utils/task_model.py`, `utils/desktop_tasks.py`, `utils/task_desktop.py`, `utils/task_openai.py`):**
  - Sanitized whitespace-only entries in planner `steps` and converted malformed `steps` payloads into recoverable `BadStepsFormat` feedback (zero desktop input dispatched) instead of terminating multi-turn tasks mid-run.
  - Upgraded `View.corroborates()` with neutral framing-word filtering so genuine paraphrased `done` completions whose numbers and salient on-screen identifiers all verify via UIA/OCR succeed cleanly while remaining strictly fail-closed on wrong numbers or unverified claims.
  - Added read-only Windows `HideFileExt` detection (`current_screen.explorer_hint`) on File Explorer windows so inline F2 renames omit `.txt`/extensions when Explorer hides extensions (preventing `file.txt.txt` double extensions).
  - Clarified single-click/field batching rules across OpenAI and Gemini/subscription prompts (`PROMPT_CACHE_KEY` bumped to `v10`) and separated zero-input pre-execution batch recoveries (`5`) from local execution error recoveries (`3`).

## 0.16.3 — 2026-12-31

- **Add Parallel Speculative Capture + UIA Prefetch & Adaptive Wide Dual-Monitor Overview (`utils/screen_windows.py`, `utils/task_desktop.py`, `utils/voice_commands.py`, `utils/command_panel.py`):** Added non-throwing `warm_reader()`, parallelized desktop capture + overview encoding with UIA scanning inside `prefetch_desktop()` (cutting warm Turn-1 `observe()` from ~250 ms to ~0 ms while respecting `ProtectedField` and screen privacy), forwarded pre-focus foreground targets on `Ctrl+Space`, and bumped `balanced` overview resolution `2048 → 2400` on ultra-wide multi-monitor desktops (`aspect >= 2.6`).
- **Upgrade `AI Providers` Live Telemetry, Budget Alerts & Quick Actions (`utils/route_health.py`, `utils/desktop_tasks.py`, `utils/qt_bridge.py`, `ui/aurora/AgentRoutingPanel.qml`):** Added a visible-only 1-second live cooldown countdown ticker with automatic one-shot refresh at `0s`; added amber `Near spend cap (80%+)` and `Promo expires in Xd` soft warnings; added content-free per-route EWMA latency and 20-call success-rate captions (`Avg 2.4s · 100% ok`); made inline `Pin`/`Pinned` toggles always visible on every route card; and added a top-card **Copy diagnostics** button.
- **Add Skydive / Raycast Agent Bar Power-User UX (`utils/voice_commands.py`, `utils/command_panel.py`, `ui/aurora/AssistantDock.qml`):** Added session-only `Up`/`Down` prompt history recall (last 20 prompts, preserving unsent drafts, strictly excluded from disk and diagnostics), 1-click **Retry** and **Follow up** actions on finished/alert/paused cards, and per-monitor Agent Bar smart placement so pressing `Ctrl+Space` opens on the cursor's current monitor with its own independent saved anchor.
- **Six Real-World Execution & Reliability Fixes (`utils/freefall/commands.py`, `utils/desktop_tasks.py`, `utils/task_batch.py`, `utils/task_gemini.py`, `utils/task_openai.py`, `utils/task_model.py`):** Added `rightclick #N` element-ID context-menu support; tracked `any_changed` across turns so a redundant penultimate click never causes false `"Could not verify the final action"` failures; raised progressing `el_press` repeat cap `3 → 8` for `Find Next` / pagination buttons; allowed File Explorer shell item keys (`f2`, arrows, `enter`, `escape`) without `"The input field changed"` aborts plus hidden-extension F2 rename guidance; added one bounded `0.8s` interruptible retry on transient Gemini HTTP `502`/`503`/`504`; and permitted up to 3 consecutive identical-target `scroll` actions in a single batch.

## 0.16.2 — 2026-12-31

- **Fix HTML `<select>` dropdowns & Win32 right-click context menus (`utils/command_desktop.py`, `utils/desktop_tasks.py`):** Kept `foreground()` returning the owning `Target(..., menu_open=True)` under `GUI_INMENUMODE`; permitted dropdown arrow/Enter/Escape navigation and same-PID popup `listitem`/`menuitem` focus on active `combobox` controls without aborting; added `0.18s` context-menu settle, same-PID popup clicks, and a 120 ms focus-settle retry on non-autonomous routes.
- **Fix per-mark annotation anchoring & pinned-note survival (`utils/annotations.py`, `utils/voice_commands.py`):** Added per-mark `bind_anchors_per_mark()` so a desktop-wallpaper or unanchored callout never wipes valid sibling marks, and preserved `pin=True` marks across `_check_anchors()` and `marks_after_input()` until explicitly cleared with `Esc` or **Clear marks**.
- **Add capability-aware vision routing & richer spatial context for Antigravity CLI (`utils/agent_routing.py`, `utils/task_desktop.py`, `utils/task_model.py`, `utils/desktop_tasks.py`):** Added `task_prefers_vision()` and `select_preferred_route()` (strictly respecting Pinned mode and Paid Opt-In!) plus Stage-B UIA-sparse promotion and a calm dismissible **Vision Capability Hint** (`visionNotice`) when only text/OCR `antigravity_sub` is active; enriched non-vision `observe(full_desktop=False)` with compact `open_windows`, `monitors`, `active_window_state`, and up to 48 scrubbed spatial `ocr_elements`; enabled safe `steps` batching and `type "..."` without an image on `antigravity_sub` (cutting Calculator → Notepad from 20 turns / 128.8s to 5 turns / 35.7s), plus clean rejected-batch recovery on non-autonomous routes.
- **Harden Gemini Free, scrolling, Guide pills, and clipboard paste (`utils/task_gemini.py`, `utils/screen_windows.py`, `utils/desktop_tasks.py`, `utils/windows_input.py`):** Enabled full dual-monitor vision on `gemini_free` with active legacy Decision 2 keys; removed deprecated HTTP 404 Gemini 2.5 models and required `"generateContent"` in `test_connection()`; raised scroll cap `24 → 36` in both `desktop_tasks.py` and `screen_windows.py` with explicit Desktop wallpaper/boundary feedback and `ctrl+f` guidance; safely capped `steps` batches to 5 instead of aborting on 6+ valid steps; removed the duplicate `"1 · "` Guide Step pill prefix; and added clipboard-sequence-guarded paste restoration (with MIT attribution to OpenSky in `packaging/THIRD_PARTY_NOTICES.md`).
- **Upgrade `Commands → Activity` with 15-Run History & 1-Click Redacted Diagnostics (`utils/task_trace.py`, `utils/voice_commands.py`, `utils/qt_bridge.py`, `ui/aurora/TaskActivity.qml`, `ui/aurora/AssistantDock.qml`, `ui/aurora/AgentRoutingPanel.qml`):** Added an in-memory 15-run content-free `recentRuns` ring buffer (mode, route + model, turns, wall time, failover badge, estimated cost tier, outcome — zero prompts, typed text, or keys) and a **Copy diagnostic JSON** button alongside **Copy timing report**.

## 0.16.1 — 2026-12-31

- **Fix Antigravity CLI (`agy.exe 1.6.1`) 4× retry loop & multi-step refusal (`utils/task_model.py`, `utils/command_planner.py`):** Removed `--json-schema` (which caused `agy.exe` to re-prompt 3 extra times when `tools: []` disabled `finish`), added `--disable-slash-commands` and explicit external-host execution protocol guidance — cutting turn latency ~3× (`~15s → ~4.9s`), saving 75% subscription quota, and restoring 100% first-turn multi-step UIA actions; fixed `agy usage` dual-bucket parsing to report the tighter (`min`) of Five-Hour and Weekly Gemini limits with its matching reset timestamp.
- **Harden OpenAI Subscription (Codex CLI) routing (`utils/agent_routing.py`, `utils/route_health.py`, `utils/task_codex.py`):** Removed `gpt-5.4` and `gpt-5.4-mini` (unsupported on ChatGPT accounts) from `openai_sub` while keeping them on `openai_paid`; added human-readable Codex reset-date parsing (`"try again at Jan 6th, 2027 3:48 AM"` → UTC ISO + auto-recovering cooldown) and model-unsupported classification; passed `-c approval_policy="never"` to silence stderr warning spam.
- **Upgrade `AI Providers` & `Controls` UX (`utils/voice_commands.py`, `utils/qt_bridge.py`, `ui/aurora/AgentRoutingPanel.qml`, `ui/aurora/CommandsPage.qml`):** Added automatic throttled startup/tab-open CLI probing (`Checking…`), clear `Key needed` / `CLI not installed` / `Not signed in` / `Opt-in required` badges, zero-token read-only **Test** buttons per route (locally enforcing Paid Opt-In with zero network calls), and replaced the legacy 4-button Engine row on `Controls` with a live 5-route priority summary pill and **Configure AI Providers →** shortcut.
- **Add Pace-Aware Speed Tuning & Gemini Keep-Alive Pool (`utils/task_codex.py`, `utils/task_gemini.py`, `utils/task_openai.py`, `utils/desktop_tasks.py`):** Threaded `Quick` / `Balanced` / `Precise` into pace-aware JPEG quality/chroma subsampling (`74/4:2:0`, `80/4:2:0`, `86/4:4:4`), adaptive reasoning effort / `thinkingConfig` with automatic fallback, and a thread-safe persistent HTTPS keep-alive pool for Gemini routes.
- **Add Skydive Visual Primitives (`utils/annotations.py`, `utils/command_panel.py`, `ui/aurora/AssistantAnnotations.qml`, `ui/aurora/AssistantDock.qml`):** Added `circle` radial highlight rings, `step` circular numbered callout badges (`1..9`), `spotlight` soft dim scrims with crisp `destination-out` target cutouts, and `pin` persistent marks (bypassing the 45s TTL and surviving new tasks until cleared with `Esc` or **Clear marks**, with an amber `Pinned` pill in the Agent Bar).
- **Add Custom Assistant Prompt Voice Macros (`utils/key_phrases.py`, `utils/system.py`, `utils/qt_gui.py`, `ui/aurora/KeyPhrasesPage.qml`):** Added **Assistant Prompt** (`prompt:<instruction>`, up to 300 chars) as a 3rd Key Phrase target type with starter chips, live Dry-Run Tester preview, purple `PROMPT` badges, and safe main-thread dispatch respecting busy and read-only safety guards.

## 0.16.0 — 2026-12-30

- Add **5-Provider Desktop Agent AI Routing** (`utils/agent_routing.py`, `utils/task_codex.py`, `utils/task_gemini.py`, `utils/command_planner.py`, `utils/task_openai.py`, `utils/task_model.py`) with independent model selection per route:
  - **OpenAI Subscription (Codex CLI — `openai_sub`):** Full dual-monitor vision planner running `codex exec` in strict read-only, no-tools, ephemeral mode (`*_API_KEY` env vars stripped, JSONL tool-event guard rejecting any shell/file/MCP/web-search tool call) supporting `gpt-6.1-terra`, `gpt-6.2-sol`, `gpt-6.3-astra`, `gpt-5.4`, and `gpt-5.4-mini`.
  - **Antigravity Subscription (`antigravity_sub`):** Parameterized selectable models (`gemini-helium-high/medium/low/xhigh`, `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`), read-only `agy usage` quota & ISO reset tracking, and `agy.exe 1.6.1` compatibility with strict zero-tool execution enforcement.
  - **Gemini Free API (`gemini_free`)** & **Gemini Paid API (`gemini_paid`):** Direct HTTPS `v1beta/models/<model>:generateContent` with separate Free vs Paid project API keys and independent model choices.
  - **OpenAI Paid API (`openai_paid`):** Dedicated Desktop Agent API key strictly isolated from Dictation STT (`CtrlSpeak/OpenAI/APIKey`), with explicit user opt-in copy helper if desired.
- Add **Ranked Automatic Failover & Anti-Duplicate-Action Safety** (`utils/desktop_tasks.py`, `utils/voice_commands.py`, `utils/task_trace.py`): priority-ordered failover (`openai_sub` → `antigravity_sub` → `gemini_free` → opt-in paid routes) executes strictly during planning **before** any desktop input is sent for a turn — never duplicating clicks, typing, or shortcuts — re-observes across vision ↔ text-only transitions, preserves Ask-only and Guide-only read-only guarantees, and surfaces clear fallback notices + content-free failover metrics in Activity.
- Add **Billing Protection, Promotional Credits & Rate-Limit vs Credit-Exhaustion Detection** (`utils/route_health.py`, `utils/credential_store.py`): paid routes (`gemini_paid`, `openai_paid`) default to disabled (`enabled=False`, `paid_opt_in=False`, `allow_paid_fallback=False`) and require explicit opt-in for both primary use and failover; transient HTTP `429` RPM/TPM/5xx rate limits trigger short auto-recovering cooldowns (`15–300s`) without falsely marking credits depleted, while true `insufficient_quota`/`BILLING_DISABLED` or pre-flight promo/spending-cap exhaustion pause cleanly; content-free SQLite ledger (`agent-spend.sqlite3`) tracks promotional credits (with optional expiry) and self-funded spending caps per paid route.
- Add **Aurora Glass `AI Providers` Panel & Agent Bar Quick-Switcher** (`ui/aurora/AgentRoutingPanel.qml`, `ui/aurora/CommandsPage.qml`, `ui/aurora/AssistantDock.qml`, `ui/aurora/TaskActivity.qml`): reorder priority (`↑`/`↓`), toggle routes, pick models, manage isolated credentials, configure paid opt-in/promo budgets, monitor live cooldowns/quota bars, switch routes from the floating Agent Bar, and keep Dictation/STT routing completely separate and untouched.

## 0.15.36 — 2026-12-29

- See the current action, display, elapsed time and step in one compact bar. Ask only and Guide use read-only indicators. The status line leaves out the prompt, typed content and control names.
- Keep the clock from moving the bar or resetting the pointer. Follow the active stage with a short color transition that respects reduced motion.
- Handle a physical mouse-down and the Pause button release once. A late release cannot cancel a newer request or erase the paused task. Show Pause when you can steer and Stop for operations that end.

## 0.15.35 — 2026-12-29

- Keep a selected search box, editor or dropdown tied to its Windows accessibility identity. Accept an inner browser editor only when the live control path connects it to the selected field.
- Stop the rest of a sequence if another field takes focus. Recheck after Tab or a line break and while sending a shortcut or a long text entry. A partially sent prefix stays in place.
- Catch controls that change while the pointer travels. The existing point check now returns both the action risk and the edit identity in one native lookup.

## 0.15.34 — 2026-12-29

- Keep activity in another window or on another monitor from making a stalled click look successful. Measure the changed portion of the target, including off-centre and background windows.
- Check native window state, the named display and local evidence before accepting a completion claim. Conflicting numbers or an unverified screen change leave a clear message in Activity.
- Allow a final local observation for late results. An unsupported completion claim no longer triggers three extra planner calls or another attempt to send input.

## 0.15.33 — 2026-12-29

- Choose Earlier and Latest to review recent responses locally. Alt + Up and Alt + Down work in the input. Copy uses the visible response. Typing returns to the current exchange.
- Bind new questions to the current goal. Follow-ups no longer include the previous task’s typed arguments or raw observations in action history.
- Choose Talk during a spoken reply or hold the command key to interrupt. The microphone waits for the voice to stop and shows when to speak. Type and Esc cancel the handoff.

## 0.15.32 — 2026-12-29

- Compare screen checks, planner time, review time and other work in a labelled timeline. See when a target moved or a batch stopped early.
- Copy only timing, version and category data. Prompts, responses, app names, coordinates, images and audio stay out of the report.
- Clear the in-memory activity list separately from your current conversation. Turning off Commands clears both.

## 0.15.31 — 2026-12-29

- Quick makes smaller overviews for large displays. Precise lets you follow movement and see more detail. Balanced keeps the previous defaults.
- An open cursor ring helps keep the target visible. A brief arrival pulse respects reduced motion.
- The assistant shares one change measurement across its checks and only inspects the native focused area if needed. Original masked pixels remain available for closer inspection.

## 0.15.30 — 2026-12-29

- The optional playback switch uses a local output-level meter. It never captures speaker audio. Hold-Ctrl and F8 remain available.
- A clear badge explains whether the listener is paused for sound or waiting for a usable Windows output. Key phrase switches remember their settings.
- Late transcriptions cannot reuse disabled shortcut rules. Windows rechecks focus before sending passive shortcuts and wheel input.

## 0.15.29 — 2026-12-29

- A new Aurora review card shows the destination app, action and remaining time. Allow once approves one step. Esc cancels.
- Local checks cover sensitive controls, outgoing messages, permission prompts, terminal input and unexpected clipboard shortcuts. New focus or an unsafe step stops a batch.
- Passwords, common token formats and secret-bearing links receive stronger filtering before planner retries. A protected Windows control blocks the pointer probe.
- Use Ask only or Guide for unfamiliar content. See the desktop security guide for what stays visible to a planner and what needs manual review.

## 0.15.28 — 2026-12-29

- Measure labels at the monitor’s actual scale, separate crowded instructions and move the Agent Bar out of the way when space allows.
- Reject missing controls and coordinates outside your monitors. Keep arrows with their targets at a monitor seam.
- Retire stale pointers after window changes, scrolling or typing. The guide keeps its text and refreshes when you ask.
- Use window geometry for the periodic check, without new screenshots or model requests. A mark cannot count as evidence that another action worked.

## 0.15.27 — 2026-12-29

- Ask a follow-up by voice or text. Each question uses one fresh screen observation with the selected engine and can consume provider quota.
- An application-level check rejects executable answers, batches, credential prompts and sensitive labels before they reach the desktop.
- The mode stays on after Esc. Choose End Ask to clear both drafts and the conversation before returning to actions.
- A new Windows fixture gives the same visible tab to the guide, question and action paths to test their different effects.

## 0.15.26 — 2026-12-29

- Choose Guide me or say “Walk me through…” with Autonomous tasks enabled. You control every click and key.
- Use Back and Forward to revisit text without sending another screen. Next step and Check screen use the selected engine and may count against its quota.
- A physical click clears the old highlight. Completion needs evidence in the current view. End guide or Esc returns to ordinary requests.
- Guide sessions are bound to one engine, expire after 15 idle minutes and reject actions, action batches and sensitive instructions.

## 0.15.25 — 2026-12-29

- Choose Read beside an answer or turn on Read answers aloud under Commands to hear short replies to spoken requests. Automatic playback starts off.
- Readout uses a local Microsoft desktop voice. No text is sent to another service for playback. CtrlSpeak skips potential secrets, links and markup, though others nearby can still hear private content.
- Listening for key phrases pauses during speech. The voice follow-up countdown waits for playback to finish. You can interrupt with Listen, Esc or a dictation key.
- The visual answer remains available if a voice is missing or Windows audio is unavailable.

## 0.15.24 — 2026-12-29

- Turn on Voice follow-ups in Commands to get a visible 12-second reply window after a spoken question. Silence sends no audio. Typed requests leave it off.
- The Agent Bar keeps the question visible while listening. Choose Type to discard pending audio without losing the conversation. A reply that starts in time can finish naturally.
- Follow-up requests can refer to a just-completed task. The conversation stays in memory for up to 15 minutes, clears on engine changes and never grants approval for another action.
- Fixed an expired result staying visible after dismissal and reset scrolling when a new answer arrives.
- Fixed an updater race that could accept a patch completed after its deadline if it exited before the first process poll.

## 0.15.23 — 2026-12-29

- Reorganized Commands around a single request field, editable examples, keyboard-friendly navigation and a clearly labelled Autonomous tasks switch. Examples wait for Run.
- Auto and explicit engine choices now show the relevant setup, sharing scope and model. Unavailable engines cannot inherit a different provider’s ready state.
- Save a verified Helium sign-in even when Commands is off. No assistant access starts from saving the preference. CtrlSpeak checks the same CLI and login on startup.
- Added focus and reduced-motion treatments for keyboard navigation, switches and page changes.

## 0.15.22 — 2026-12-29

- Mask recognized vaults and security windows before OCR or image processing, including overlapping windows running as administrator. Pause when a protected field is focused or a mask is uncertain.
- Drop unused captures after 2.5 seconds, cancellation or a change of desktop. Check the foreground process, window list and display layout before using a prepared image.
- Keep task context with the selected provider. Filter common credential formats from text observations and remembered turns. Hide sensitive content in ordinary documents before sharing either screen.

## 0.15.21 — 2026-12-29

- Stop queued typing if a dialog, another window of the same app or a different process takes focus. Check the destination again after the pointer moves and when a newly opened app finishes painting.
- Inspect the updated screen before using coordinates after typing or a keyboard shortcut. Check monitor gaps and recognized sensitive buttons before a sequence begins.
- Keep the Windows browser verification inside its own temporary profile and verify both loaded tabs before testing speech and search.

## 0.15.20 — 2026-12-29

- Add **safe multi-action batching** (`utils/task_batch.py`, `utils/task_openai.py`, `utils/desktop_tasks.py`, `ui/aurora/AssistantDock.qml`): OpenAI Vision can chain up to 6 validated actions in a single turn (such as `type #N -> press enter` or `click X Y -> type`), guarded by OpenSky-style pre-batch stale-coordinate validation, solo-only review/`done`/`reply`/`say` isolation, mid-batch focus/cancellation checks without auto-retry, and live `"Step N · Action k/m"` Agent Bar narration — cutting multi-step task wall times by **>2x** on live dual-monitor workflows.
- Add **speculative Turn-1 desktop capture** (`utils/task_desktop.py`, `utils/voice_commands.py`, `utils/command_panel.py`): warm background capture begins as soon as the Agent Bar opens or voice listening starts (`2.5s` TTL with HWND & display validation), cutting Turn-1 observation latency from `~328 ms` to `~62 ms`.
- Fix **multi-clause & locale-decimal completion corroboration** (`utils/task_desktop.py`): `View.corroborates()` now verifies salient facts, hyphenated codes, and `.` ↔ `,` locale decimals (e.g. `437,6` vs `437.6`) across `controls + local_ocr + open_windows + verified_outcomes` while remaining fail-closed, eliminating false `done` rejections.
- Add **read-only Administrator / UIPI window awareness** (`utils/desktop_windows.py`, `utils/task_desktop.py`, `ui/aurora/AssistantDock.qml`): ordinary input stays strictly fail-closed while read-only `elevated_windows` metadata lets the assistant explain elevated-window blocks cleanly with an amber `ADMIN` guidance card in the Agent Bar.
- Polish **on-screen annotation arrowheads** (`utils/annotations.py`): arrows targeting UIA `#N` controls or compact buttons now snap ~5px outside the nearest bounding edge so arrowheads never obscure button text.
- Fix Windows Guide verification event-loop starvation (`scripts/verify_assistant_aurora.py`) and update MIT attribution in `packaging/THIRD_PARTY_NOTICES.md`.

## 0.15.19 — 2026-12-27

- Add **Skydive-style on-screen visual annotations** (`utils/annotations.py`, `ui/aurora/AssistantAnnotations.qml`) rendered as passive, click-through, capture-excluded Aurora Glass overlays across single and mixed-DPI dual-monitor desktops:
  - **Floating labels & smart relative callouts** (`callout` with optional connector arrow and 4-side collision-free auto-placement so labels never cover the target they describe).
  - **Directional arrows** (`arrow`, straight or curved, with double-pass white contrast halos and filled arrowheads pointing directly to any UI coordinate or `#N` element).
  - **Element & region bounding-box highlights** (`box` with translucent glow, white contrast halo, and optional outside caption).
- Extend OpenAI Vision strict schema (`RESPONSE_SCHEMA` `annotations` array, up to 8 coordinated marks per turn alongside `reply`, `done`, `say`, or desktop actions) and Freefall draw-verb fallback parity (`box`, `highlight`, `arrow`, `label`, `card`, `text`, `clear`), reusing Freefall's `asks_for_secret`, `strip_links`, and `DrawBudget` safety guards.
- Add automatic 45s annotation lifecycle with immediate dismissal on new tasks, `Esc`, stopping the assistant, or the new compact **`Clear marks`** pill in the floating Agent Bar.

## 0.15.18 — 2026-12-27

- Prioritize **OpenAI Vision (`gpt-6.1-terra`)** first under Auto (`task_provider == ""`) whenever an OpenAI key is saved in Windows Credential Manager (so users who also have a legacy Gemini key never silently fall back off OpenAI Vision), route natural-language requests to the autonomous vision runner whenever vision/tasks are enabled, and fall back to the runner if a local window command finds no exact title match.
- Eliminate installed-app self-cancellation on multi-monitor clicks, double-clicks, drags, and scrolls by filtering Windows `LLMHF_INJECTED` / `LLMHF_LOWER_IL_INJECTED` synthetic mouse events on the global mouse observer (mirroring `LLKHF_INJECTED` on keyboard while keeping physical human takeover instant), fixing dual-monitor `normalize_absolute()` rounding, passing `arrived` on drags, and preserving `WDA_EXCLUDEFROMCAPTURE` + external foreground focus restoration across Agent Bar submit.
- Add general, non-hardcoded desktop tactics for dynamic media and hover-driven UI across all web and desktop apps: `move X Y` hover-to-reveal with 3px wake nudge and settle delay, lively animated-surface click tolerance (`allow_lively`) that accepts playing video without bypassing static-popup or review guards, full general safe keyboard shortcut support (`a–z`, `0–9`, `f1–f12`, punctuation, media, and modifiers with dangerous chords blocked/review-gated), and structural/visual-delta completion corroboration for visual-only fullscreen transitions.

## 0.15.17 — 2026-12-26

- Route all natural-language Desktop Assistant requests directly to OpenAI vision (`gpt-6.1-terra` / `gpt-6.2-sol` / `gpt-6.3-astra`) when OpenAI autonomous tasks are armed, so requests like *"maximize the YouTube video that is playing"* go straight to the AI agent instead of being intercepted by legacy local window-title regexes.
- Enable the Always-On Key Phrases wake listener by default (`key_phrases_enabled = True`) alongside `assistant_auto_enable = True` for true zero-setup startup readiness.

## 0.15.16 — 2026-12-26

- Add **Key Phrases** (dedicated Aurora Glass sidebar page + Tray status pill/toggle): optional always-on passive wake listener with two-stage `IsolatedPhraseGate` (250ms pre-roll, monologue pre-silence guard, adaptive duration ceiling, cooperative `<30ms` PortAudio yield whenever dictation/commands run) plus Hold-Ctrl / Hands-Free isolated phrase interception. Ships with 9 configurable starter presets (`Hey assistant` → Start Agent Listening, `Hey Skydive` → `Ctrl+Shift+Space`, `Escape`, `Copy this`, `Paste this`, `Select all`, `Cut this`, `Scroll up`, `Scroll down`), isolation-safe 4-tier fuzzy matching, Live Dry-Run Tester, OS hotkey/wheel injection, and `Ubuntu GPU → OpenAI` default route.
- Simplify the **Commands** page to Skydive-grade clarity with a single clean Hero Card (`Open Agent Bar (Ctrl+Space)`, inline prompt + `Run`, `Model`, `Hotkey`, `Ready on startup`) and collapsed `Advanced & legacy options`. Enable zero-click startup readiness (`assistant_auto_enable=True` default when an engine is ready), auto-arm OpenAI under Auto provider (`""`), auto-arm on `Ctrl+Space`, add `"Ask CtrlSpeak"` / `"Commands"` / `"Key Phrases"` tray launchers, and make the floating Agent Bar draggable across Display 1 and Display 2 with `_force_foreground` focus restore.
- Fix real-world reliability and speech feedback: calibrate `EnergyVAD` ambient floor over the first 150ms to prevent room-hum silence uploads, map empty transcripts to honest `"No speech detected..."` instead of `"Speech route unavailable"`, support 24-tick fast scrolling without redundant recapture, add cross-turn `note` scratchpad and `LIMIT=30`, add Save-As/dev shortcuts (`Alt+N`, `Alt+S`, `Ctrl+Shift+P`, `Ctrl+P`, `Ctrl+Shift+C`, `Win`), preserve indentation/tabs in agent typing, auto-select `*.txt` placeholders in `#32770` Save As dialogs, session-cache Start Menu apps, and improve monospace console OCR corroboration.

## 0.15.15 — 2026-12-24

- Cut local desktop-agent latency ~3x with persistent `ScreenReader.exe serve` NDJSON worker, 2-thread parallel observation, patch-only visual change verification, faster cursor glide (`0.10s`), OpenAI HTTP keep-alive + `prompt_cache_key`, and `reasoning: low` routing for faster turns.
- Restore full 126-rule gateway dictionary cleanup + S1 Mini voice normalization for Agent Bar voice commands while keeping closed-grammar commands on raw text and `feedback_capture_method="disabled"`.
- Add zero-mutation Screen Q&A (`reply`), conversational follow-ups (`say` + `ConversationState`), persistent Aurora Glass QUESTION/PAUSED/scrollable REPLY cards with one-click Copy and `Esc` Pause-and-Steer, plus Windows 10 UWP Calculator `VK_DECIMAL` locale-safe typing and ConHost `get_focused_control()` stability fixes.

## 0.15.14 — 2026-12-24

- Add the OpenAI Responses API dual-monitor vision desktop agent (`gpt-6.1-terra` default, switchable to `gpt-6.2-sol`, `gpt-6.3-astra`, Gemini, or Helium) using your saved Windows Credential Manager OpenAI key with `store: false`, password-manager blackout, 1:1 `inspect` zoom, dead-zone protection, and high-consequence review gating (payments, deletions, and credentials).
- Upgrade the Aurora Glass floating Agent Bar (`AssistantDock`) and Commands page with inline text input, voice `Listen`, live model switcher pill, dedicated Agent Bar hotkey (`Ctrl + Space` default, separate from Right/Left Ctrl dictation), live step progress, instant `Esc` Stop, capture exclusion (`WDA_EXCLUDEFROMCAPTURE`), and crisp inline results.
- Improve Windows 10 reliability across UWP apps (`Calculator`, `Settings`), Chrome multiline typing and shortcuts (`MapVirtualKeyExW` scan codes + `KEYEVENTF_EXTENDEDKEY`), dual-monitor window arrangement (`window` verb + overhang handling), clipboard sequence verification, and `AttachThreadInput` foreground focus handoff.

## 0.15.13 — 2026-12-22

- Remove the five-minute cutoff for Antigravity CLI downloads. Slow connections can finish while data keeps arriving. The installer still verifies the download before installation.

## 0.15.12 — 2026-12-22

- Remember Helium when you enable it on Windows. Starting Assistant or Commands checks your existing CLI sign-in in the background and reconnects automatically.
- Disable Helium to clear the saved choice, even with Commands off. Listening, autonomous tasks and screen sharing stay off at startup.

## 0.15.11 — 2026-12-22

- Set up the Google Antigravity CLI directly from Commands on Windows. Reuse an existing installation and sign-in or install the verified portable executable in Local AppData without editing PATH.
- Show download progress and verify sign-in after browser approval. Keep Helium activation separate.

## 0.15.10 — 2026-12-22

- Remove manual rollback to 0.9.0. Keep automatic recovery from a failed startup.
- Retire obsolete Tk screens, test fixtures, build specifications and preview guides.
- Run release builds alongside service checks and skip redundant compression of binary artifacts. Reclaim temporary test storage after successful local runs.

## 0.15.9 — 2026-12-22

- Add optional autonomous Windows tasks through typed Run, F8 and Listen. Show progress and allow interruption between decisions.
- Use Freefall's action parser and numbered control tables. Reinspect the window after each step, check the focused field before typing and require visible evidence for completion.
- Use Helium through the signed-in CLI or Gemini through a configured API key. Window images require separate consent.
- Keep the existing update feed, service base and rollback to 0.9.0.

## 0.15.8 — 2026-12-21

- Show microphone state, a Listen button, the last spoken phrase and a typed Run field on Windows. Keep practice separate.
- Resolve controls using UI Automation, Freefall matching, optional Decision 2 label selection, local OCR and separately enabled Gemini vision. Use relative positions, icons, ordering, recent interactions and multiple pages of numbers.
- Verify switch states, use a real click for list rows, resize windows and inspect the app again between up to five explicit steps.
- Keep the existing service base and the rollback to 0.9.0. Retry brief Windows file locks during update handoff.

## 0.15.7 — 2026-12-21

- Includes the multi-display controls from the unpublished 0.15.6 candidate.
- Ask for numbered controls, distinguish matching labels by their group, and review near matches.
- Use native Windows actions where available. Confirm state changes, check scroll direction locally and re-read controls for a second step after verified navigation.
- Follow the active speech route for commands. OpenAI can transcribe commands when the GPU is offline, with a configured key and an eligible route. API charges may apply.
- Ship the desktop patch against the unchanged 0.15.5 service. Preserve signed updates and the 0.9.0 rollback.

## 0.15.6 — 2026-12-21

- Find ordinary Windows applications by title, app and display. Select between matching windows.
- Minimize, restore, maximize, focus, center and move windows across displays or into halves of their work areas.
- Point, click, double-click, right-click and scroll inside named applications. Use the floating assistant with F8. Keep existing dictation and browser workflows.

## 0.15.5 — 2026-12-21

- Windows can find and click visible targets by name. It reads accessible controls and falls back to Windows text recognition. Gemini vision is optional and requires permission to send the active window area to Google.
- Choose **Commands → Start assistant**, then hold F8 for one command or tap it for hands-free listening. The floating bar shows microphone state, and an animated pointer marks the target.
- Use the existing signed updater and retain the 0.9.0 recovery option. This release combines the 0.15.2 through 0.15.5 development milestones.

## 0.15.1 — 2026-12-21

- Save a Gemini Decision 2 key and its monthly limit in Windows Credential Manager. Enabling Commands restores them without restoring label sharing, shortcut permissions or Helium.
- Find the per-user Antigravity CLI even when Windows PATH is long or missing the install folder. Rescan after installation and check the existing login.
- Keep rollback to the signed 0.9.0 desktop build, including verified backups retained from the 0.15.0 upgrade.

## 0.15.0 — 2026-12-21

- Added optional, session-only Decision 2 routing with a local usage meter and a separate permission for control labels (0.13).
- Added personal voice shortcuts, saved workflows and local practice on Windows and Linux (0.14).
- Added bounded browser plans, individual review, tab checks, manual confirmation of scroll and zoom, and optional planning through the official Antigravity CLI (0.15).
- Install in place through Updates. Choose Roll back to 0.9.0 to restore that signed desktop release while keeping settings and models.
- See the [setup and verification guide](docs/V0.15.0_COMMANDS.md).

## 0.12.0 — candidate

- Added a separate Windows command shortcut, preview-only practice and a session activity view.
- Added expiring approval for six browser shortcuts and an independent, read-only exact-label highlight permission.
- Kept regular dictation and the updater independent of command permissions.

## 0.9.0 — 2026-12-15

- Aurora Glass brings a light control centre, three dictation cards and
  floating indicators for listening, processing and mute.
- Try shortcuts without recording in the animated Guide. Change shortcuts
  and Live opt-in in System. Turn on Reduce motion in Capture.
- Keep using the signed updater. The download includes Qt Quick and PySide6
  and preserves your settings and models. Large updates can use a full download.
- First-run model and CUDA downloads now show progress and cancellation in
  a compact dialog. Existing routing, corrections and text insertion carry over.

See the [screenshots and verification record](docs/V0.9.0_RELEASE.md).

## 0.8.8 — 2026-12-15

- Restore Windows keyboard and mouse observers when the desktop resumes from
  sleep or hibernation, even with the Control Centre hidden. Clear missing key
  releases without inventing a shortcut or starting a second listener.
- Preserve and mute Live and Hands-free sessions during recovery. A fresh tap
  of the record key can finish the session; an interrupted Hold to Talk is
  cancelled rather than submitted on a guessed key release.
- Automated deployment checks exercise the GPU, Tiny, and Nova helper without
  billing OpenAI. This does not change normal transcription routing.

See [the release record](docs/V0.8.8_RELEASE.md).

## 0.8.7 — 2026-11-30

- Redesign Capture around three shortcut cards, session status, mic level
  and the latest result. Stack the cards on narrow windows and keep shortcut
  and audio preferences one click away.
- Show relevant dictation and recovery actions in the native tray, and
  open the requested destination from the quick panel.
- Make listening, muted and editing states easier to distinguish on the
  capsule. Show the current processing step without predicting the provider.
- Restore the intended heading sizes and improve focus, tab and scrollbar
  contrast. No change to recording keys, routing, cleanup or the API.

See [the interface and release record](docs/V0.8.7_RELEASE.md).

## 0.8.6 — 2026-11-09

- Open Midnight Signal directly with a single window. Remove the previous
  layout and bind the existing settings and update controllers to the live UI.
- Make stable updates forward-only. Keep signed verification and automatic
  recovery if the newly installed executable fails to start.
- Make Updates easier to scan in a smaller window, clear stale update actions,
  and keep Home/End/Page navigation with the focused editor or list.
- Show microphone, model and device status beside the relevant System controls.

See [the release record](docs/V0.8.6_RELEASE.md).

## 0.8.5 — 2026-11-09

- Remove shadowed legacy waveform functions, their unreachable looping
  PortAudio feedback path, and other unused helpers and imports.
- Stop shipping the obsolete loop WAV in current builds. Drop unused OpenCV
  and separate contributor test/lint packages from desktop requirements.
- Stage the existing hash-pinned Xdelta tool from checked-in upstream
  archives; clean builds no longer depend on a separate Xdelta CDN download.
- Clarify current desktop, API, build, and signed fleet release workflows.
  Keep historical documentation, artifacts, and compatibility contracts intact.
- Correct a floating-point-sensitive timeout assertion without changing runtime
  timing. No new UI, dictation, routing, cleanup, or updater behavior.

See [the cleanup and release record](docs/V0.8.5_RELEASE.md).

## 0.8.4 — 2026-11-02

- Default numeric microphone readouts to 0–100, with a saved Capture checkbox
  for RMS dBFS. Apply it live across Hold capsules, Capture/Routing and flyout.
  Keep audio gain, waveform, RMS smoothing, VAD and transcription unchanged.
- Fix a reproduced Windows gesture bug: modifier-dependent character changes
  between press/release could strand phantom held keys and block Right Ctrl.
  Track stable virtual-key identities only for gestures; preserve translated
  feedback events, injected-input filtering and editing-chord safeguards.
- Give a rate-limited readiness notice when a committed hold cannot start,
  instead of silently dropping it. Never start later automatically.
- Add formatter/settings/overlay/key regression checks, native Tk persistence
  and layout QA, and packaged meter/physical-key identity health gates.
- Preserve differential updates, coordinated fleet versions and 0.7.7 rollback.

## 0.8.3 — 2026-11-02

- Add a Midnight Signal Guide page and Capture shortcut with native vector
  keyboard animations for Hold to Talk, Hands-free and Live Dictation.
- Demonstrate configured primary/secondary keys, press/release sequences,
  listening, mute/resume, stable live phrases, editing/held results and finish.
  The preview never records, injects input or calls a transcription provider.
- Add Play/Pause, Replay and step controls; respect reduced motion, pause on
  tab changes, and cancel owned timers when the control center closes.
- Show actual Live availability and explain opt-in, cloud costs, editing
  shortcuts, cancellation and AnyDesk limitations without changing capture.
- Publish signed direct 0.8.2 → 0.8.3 executable patches for the first GUI
  patching acceptance trial; keep verified full fallback and 0.7.7 rollback.
- Coordinate gateway, worker and external Nova helper version metadata. The
  transcription API and Hermes integration contract remain unchanged.

See [verification and deployment status](docs/V0.8.3_RELEASE.md).

## 0.8.2 — 2026-10-29

- Add signed VCDIFF executable patches, exact base-version/size/SHA-256
  selection, bounded local reconstruction, full target verification and a
  one-time full-download fallback. The running executable is never patched.
- Show selected download method/size, separate reconstruction progress and
  persisted redacted transfer receipts. Retain cancellation, resumable
  downloads, startup-health rollback and explicit signed 0.7.7 rollback.
- Publish and roundtrip-test direct patches from up to three recent
  patch-aware releases. Preserve schema-1 full assets for older updaters.
- Bundle hash-pinned Xdelta 3.2.2 and its Apache-2.0 license; never fetch a
  decoder during an installed-app update. Bound subprocess time/output and
  prevent overlapping updater workers.
- Check temporary free space and bound completed-update payload caches while
  retaining audit metadata, recent rollback payloads and all recovery states.
- Bootstrap requires a full 0.8.2 install. The proposed animated mode guide
  belongs to 0.8.3 and is not implemented in this release.

See [verification and deployment status](docs/V0.8.2_RELEASE.md).

## 0.8.1 — 2026-10-29

- Normalize generic pynput `Key.ctrl` events to Left Ctrl, fixing that event
  path for the two-Control Live shortcut and isolated Left Ctrl mute/resume.
  Retain explicit Right Ctrl identity and editing-chord protections.
- Place active Live's capsule at the top centre of the active monitor's work
  area, leaving bottom-aligned terminal/CLI input visible. Keep its position
  through mute, editing, processing and completion; restore the established
  bottom position for the next Hold/Hands-free capture, including reused windows.
- Add controller/monitor, actual Windows pynput-enum and high-DPI/secondary-
  monitor placement regressions. Preserve signed rollback to 0.7.7 and all
  existing provider/API/cleanup behavior.

Build, publication and deployment evidence is recorded in the
[0.8.1 release guide](docs/V0.8.1_RELEASE.md).

## 0.8.0 — 2026-10-29

- Keep Hold to Talk and add Hands-free Dictation (double-tap primary key) and
  opt-in Windows Live Dictation (primary + secondary keys). Allow distinct
  Left/Right Ctrl or F8/F9/F10 assignments with updated on-screen hints.
- Add isolated secondary-key mute/resume, primary-key finish and explicit
  cancellation, with persistent mode/mute/editing/processing indicators.
- Send Live speech in bounded phrases after 650 ms silence or 8 seconds;
  preserve lossless audio transport and the configured provider/S1 policy.
- Pause Live around physical editing and focus changes. Hold stale or uncertain
  results for verified Copy/Discard rather than automatically replaying them.
  Never rewrite committed text or submit an Enter on a user's behalf.
- Flatten formatting only in Live and add a trusted ordinary-space separator;
  retain Hold/Hands-free paragraph preferences and API/Telegram formatting.
- Bound session/audio/queue/held-text resources, discard muted audio, and report
  backlog, partial insertion and failed requests without automatic retries.
- Add signed, user-requested rollback to 0.7.7 with settings and native
  credential-vault preservation. Keep coordinated gateway/worker/external-helper
  deployment; Windows installation remains a user action.

Published after signed Windows/Linux package checks and coordinated backend
verification. Automated evidence and remaining interactive acceptance checks
are recorded in [the 0.8.0 release guide](docs/V0.8.0_RELEASE.md).

## 0.7.7 — 2026-10-22

- Replace per-character Windows injection delays with bounded, surrogate-safe
  batches; stop on cancellation/focus change and never replay partial delivery.
- Add cancellable remote transcription, separate connection/read/total limits,
  typed actionable errors and explicit processing-stage telemetry.
- Offer manual Retry/Discard for one short-lived, memory-only failed recording;
  never automatically resend audio or retype a possibly inserted transcript.
- Bound worker/gateway admission, expose worker busy/stalled state and route
  busy workers to the next permitted provider without a long offline cooldown.
- Add correlated request/stage diagnostics and low-disk resource warnings;
  avoid sending provider-independent invalid audio through every fallback.
- Preserve lossless transport, correction rules, S1 selection/formatting and
  coordinated signed release deployment. Windows clients remain user-updated.

## 0.7.6 — 2026-09-19

- Separate S1 cleanup from desktop formatting: optional paragraph checkbox,
  visible only with cleanup enabled, safe single-line default and immediate
  saved formatting policy at injection. No API/Telegram formatting change.
- Block command control characters, normalize whitespace, prevent trailing
  submit characters, and encode non-BMP Windows input as proper UTF-16 pairs.
- Retain S1 and final normalized text in gateway audit records; add a bounded,
  escaped private desktop audit of selected and insertion text and outcomes.
- Coordinate gateway, Ubuntu worker/desktop and external Nova helper through
  the signed release pipeline; Windows clients update through the GUI.

## 0.7.5 — 2026-09-18

- Add lossless FLAC transport, compressed pass-through and bounded decoding.
- Add signed, staged fleet deployment with rollback and live canaries before
  publishing the Windows/Linux update. Keep Hermes independent of its helper.

## 0.7.4 — 2026-09-15

- Add opt-in S1-mini by Superwhisper cleanup to the Ubuntu CUDA worker, with a
  saved desktop checkbox, explicit `cleanup` API field and validated selection.
- Remove gateway CPU cleanup and its delay for clients that do not use it.
- Preserve ASR on cleanup failure: bounded input/output, hard total deadline,
  no waiting queue and a cooldown. OpenAI/Tiny bypass cleanup entirely.
- Reconcile correction-preview handling into versioned source; preserve raw and
  ordinary corrected fields, exact overrides, identities and legacy clients.

## 0.7.3 — 2026-08-18

### Fixed

- Replace the legacy correction-submission popup with a responsive Midnight
  Signal surface whose form body can scroll while status and actions remain
  visible at supported display scales and on short work areas.
- Use the real CtrlSpeak microphone artwork in both recording and processing
  overlays, preserving the same brand identity across capture phases.
- Repair **Copy last transcript** on 64-bit Windows by declaring pointer-sized
  Win32 clipboard APIs, providing a valid clipboard owner, serializing access,
  retrying bounded contention, and verifying the staged Unicode text.

### Release engineering

- Synchronize desktop, service, Windows PE, AppStream, API documentation, and
  signed-release version gates at 0.7.3.
- Add regression coverage for correction-dialog reachability, packaged brand
  artwork, tray-thread clipboard dispatch, clipboard ownership, and read-back
  failure reporting.

## 0.7.2 — 2026-08-18

### Fixed

- Add an always-visible **Hide panel** action to the Midnight Signal quick
  panel, plus Escape and window-close dismissal.
- Add **Hide to tray** to the persistent control-center header and System page
  so the management window never traps the user in an always-visible surface.
- Rename the native tray action to the truthful static label **Show / hide
  quick panel**, avoiding unsafe cross-thread Tk or native-menu state reads.
- Keep hide/close idempotent and separate from **Quit CtrlSpeak**, preserving
  recording, transcription, configuration, and tray availability while UI
  surfaces are hidden.

### Release engineering

- Synchronize desktop, service, Windows PE, AppStream, API documentation, and
  signed-release version gates at 0.7.2.
- Add deterministic visibility, repeated-close, and static tray-toggle
  regression coverage for the dismissal hotfix.

## 0.7.1 — 2026-08-18

### Fixed

- Prevent competing PortAudio lifecycles between Windows microphone capture
  and asynchronous recording/cancellation feedback, which could crash the
  packaged v0.7.0 application on right-Ctrl press with a native `_portaudio`
  access violation.
- Keep cue playback failure isolated from recording and retain bounded
  recorder shutdown and temporary-audio cleanup.
- Correct control-center, tray-flyout, recording, processing, and terminal-state
  visual fidelity against the approved Midnight Signal direction.

### Release engineering

- Synchronize desktop, service, Windows PE, AppStream, API documentation, and
  signed-release version gates at 0.7.1.
- Verify packaged Windows file/product versions against the release tag.
- Require real-device and frozen-executable recording stress plus a Windows
  event-log check; headless audio mocks alone are not release acceptance.

## 0.7.0 — 2026-08-18

- Introduced the Midnight Signal control center, tray flyout, recording and
  processing surfaces, accessible state presentation, configurable audio cues,
  and truthful provider/routing telemetry.
- Preserved the v0.6 gateway, GPU-worker, BYOK, correction, language-policy,
  and signed self-update contracts.

Detailed release contracts are in
`docs/V0.7_MIDNIGHT_SIGNAL_RELEASE.md` and
`docs/V0.7.1_HOTFIX_RELEASE.md`, with the current dismissal hotfix in
`docs/V0.7.2_HOTFIX_RELEASE.md` and the current desktop-fidelity hotfix in
`docs/V0.7.3_HOTFIX_RELEASE.md`.
