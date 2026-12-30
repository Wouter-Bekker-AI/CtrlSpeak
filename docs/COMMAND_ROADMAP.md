# From dictation to desktop assistance

Dictation stays the default. Each stage has its own test boundary. No update may silently grant a new permission. The operating system input adapter and all authorization decisions stay on the desktop. Remote transcription, the LAN server and external voice-note helpers do not accept or authorize desktop actions.

| Milestone | What the user enables | Boundary |
| --- | --- | --- |
| 0.10.0 | Push-to-command and a local preview | Show the recognized operation. No insertion or input. |
| 0.11.0 | One browser shortcut after explicit confirmation | A short-lived proposal is bound to one foreground window. Never queue, replay or retry actions. |
| 0.12.0 | Read accessible labels and highlight a requested control | A separate permission for local, read-only inspection. No automatic clicks or screenshots. |
| 0.13.0 | Optional intelligent targeting | Compare a small decision model with local matching. Require local review of a fresh target before any invocation. |
| 0.14.0 | Personal shortcuts and saved workflows | Save only approved steps. Check preconditions and outcomes anew on each run. |
| 0.15.0 | Multi-step planning | Show plans and stop on uncertainty. Require separate approval for sensitive operations. |
| 0.15.2–0.15.5 | Windows screen assistant | Target visible elements by description. Offer hands-free listening, a floating status bar, an animated cursor and optional vision. |
| 0.15.6 | Desktop and display control | Identify a window by app, title and monitor. Arrange windows and interact with their controls. |
| 0.15.7 | Contextual Windows actions | Pick numbered controls, distinguish parent groups, use native actions and re-read state for a second step. |
| 0.15.8 | [Intelligent screen understanding](SCREEN_UNDERSTANDING.md) | Use context, positions, previous targets, numbered pages and optional Decision 2. Check each transition. |
| 0.15.9 | [Autonomous tasks on Windows](DESKTOP_TASKS.md) | Use Freefall actions, active-window feedback, optional visual targeting and a new decision after each step. |
| 0.15.10 | Desktop cleanup | Remove the manual downgrade and retired GUI. Keep startup recovery and speed up builds. |
| 0.15.11 | Antigravity setup | Install the verified Windows CLI and check Google sign-in from Commands. |
| 0.15.12 | Remember Helium | Reconnect the selected CLI after restarting CtrlSpeak or Windows. |
| 0.15.13 | CLI downloads | Remove the five-minute limit on active downloads. |
| 0.15.14 | OpenAI dual-monitor agent & Aurora Agent Bar | Add OpenAI Vision (`gpt-6.1-terra`/`gpt-6.2-sol`/`gpt-6.3-astra`), capture-excluded floating Agent Bar with inline input/model switcher/dedicated hotkey, UWP/Chrome execution reliability, and 1:1 `inspect` zoom. |
| 0.15.15 | Skydive speed engine, 126-rule STT & conversational bar | Add persistent `ScreenReader.exe serve`, parallel observation, ~3x faster clicks, 126-rule gateway voice cleanup for Agent tasks, zero-mutation Screen Q&A (`reply`), `say` follow-ups, and `Esc` Pause-and-Steer cards. |
| 0.15.16 | Key Phrases wake listener & zero-click Skydive parity | Add dedicated Key Phrases page with optional always-on wake listener + Hold-Ctrl isolated phrase interception (9 presets), simplified Commands Hero Card, zero-click auto-arm, draggable dual-monitor Agent Bar, 30-step `note` scratchpad, 24-tick scroll, and honest empty-speech handling. |
| 0.15.17–0.15.18 | General dynamic media, hover-to-reveal & multi-monitor reliability | Prioritize OpenAI Vision under Auto, filter `LLMHF_INJECTED` mouse events to prevent cross-monitor self-cancellation, add `move X Y` hover-to-reveal, lively animated-surface clicks, full safe keyboard shortcuts, structural/visual fullscreen corroboration, and Agent Bar focus handoff. |
| 0.15.19 | Skydive-style on-screen visual annotations | Render click-through, capture-excluded Aurora Glass bounding-box highlights, directional arrows, and non-covering relative callout pills across mixed-DPI dual monitors in a single AI turn, with Freefall safety guards and a compact `Clear marks` Agent Bar pill. |
| 0.15.20 | Safe multi-action batching, speculative capture & UIPI awareness | Cut multi-step desktop-agent latency >2x via validated up-to-6-step batches (`utils/task_batch.py`) with live Agent Bar batch narration, speculative Turn-1 capture prefetch, multi-clause/locale-decimal corroboration, read-only Administrator/UIPI visibility with amber guidance card, and 5px edge-snapped annotation arrowheads. |
| 0.15.21 | Reliable multi-step input | Keep a sequence of clicks and keystrokes in the intended window, even when a dialog appears. |
| 0.15.22 | Screen privacy and provider boundaries | Keep protected windows out of screen observations and discard unused captures automatically. |
| 0.15.23 | Desktop Agent controls | See which engine can see your screen, find Autonomous tasks at a glance and save Helium before starting the assistant. |
| 0.15.24 | Voice follow-ups | Continue a spoken conversation without holding the command key for each reply. |
| 0.15.25 | Local spoken answers | Read an Agent Bar answer aloud with an installed Windows voice and interrupt playback to speak or type. |
| 0.15.26 | Interactive screen guides | Ask for a walkthrough, follow one numbered hint at a time and check the result on a fresh screen. |
| 0.15.27 | Ask only for screen questions | Choose Ask only in the Agent Bar or Commands to discuss the current screen without handing over mouse or keyboard control. |
| 0.15.28 | Pointers that stay with their targets | Screen hints now reflow for each display and clear when their target is no longer reliable. |
| 0.15.29 | One clear review for consequential actions | See the proposed action and destination before approving one desktop step. |
| 0.15.30 | Quieter wake phrases during playback | Pause passive wake phrases while Windows is playing sound and resume automatically after quiet. |
| 0.15.31 | Choose the pace of your desktop assistant | Quick, Balanced and Precise let you choose pointer speed and the level of detail in an OpenAI desktop overview. |
| 0.15.32 | Desktop request timings | Find slow steps in Commands → Activity and copy a report that omits your screen contents and conversations. |
| 0.15.33 | Follow a conversation in the Agent Bar | Revisit an answer, interrupt a spoken reply or continue the current question without losing your place. |
| 0.15.34 | Verify the window that received the action | The assistant checks the target window before reporting progress and can confirm a late result locally. |
| 0.15.35 | Keep multi-step input in the intended field | The assistant checks which editor owns the keyboard before typing and pressing Enter, even when two controls share one window. |
| 0.15.36 | Follow the assistant while it works | Watch the Agent Bar move through Look, Plan, Act and Check. Pause an autonomous task and give a correction without losing the conversation. |
| 0.16.0 | 5-Provider Desktop Agent Routing, Ranked Failover & Billing Protection | Independent selectable routes (`openai_sub` read-only Codex CLI, `antigravity_sub` selectable models + quota tracking, `gemini_free`, `gemini_paid`, `openai_paid`), pre-dispatch zero-duplicate-action failover, isolated Free/Paid/STT credentials, paid-off-by-default opt-in guards, promo credit & spending-cap ledger, transient rate-limit vs credit-exhaustion detection, and the Aurora Glass `AI Providers` panel + Agent Bar quick-switcher. |
| 0.17.0 | Reliable voice assistance and recovery | Review each permission, platform and recovery path independently. |

## Next proposed updates

### 0.16.0 · Optional voice conversations

Start with a short exchange in Commands. If you say “Make it bigger” and the target is unclear, CtrlSpeak could ask “Do you mean zoom in on this page?” You could clarify, interrupt the reply or cancel. The existing on-screen review would still be required before CtrlSpeak sends a shortcut. Ordinary dictation would stay unchanged.

Prototype spoken replies with the operating system’s built-in voice first. Measure the time to the first spoken word, how quickly speech stops when interrupted, what data leaves the PC and the cost per exchange. Check that CtrlSpeak cannot mistake its own voice for a command.

### 0.17.0 · Reliable voice assistance and recovery

Check which permissions each feature needs and what happens when the active window changes, the computer sleeps or a provider goes offline. For example, if you switch tabs during a review, CtrlSpeak should discard the old approval, tell you what stopped and let you start again. It must never replay a step that might already have run.

Test each supported feature on its target platform. Verify that turning Commands off revokes session permissions, that ordinary dictation still works independently, and that updates and rollback preserve settings.

### Beyond 0.17.0

Use the results of these trials and feedback from everyday use to choose the next milestones. The roadmap stays open after 0.17.0.

## Design commitments

- Reuse the microphone, Whisper, lossless transport, cancellation, Aurora Glass, signed updater and rollback. Never route ordinary dictation into an executor.
- Bind the purpose at key-down and recognize only a completed recording. Use the key release or a separate hands-free voice detector to finish an utterance without changing Live dictation. Use raw recognition for decisions. Neither formatting nor correction rules may grant authority.
- Use embedded Whisper or the active gateway route. From 0.15.7 a caller-supplied OpenAI key allows paid recognition on compatible routes. Preserve the raw utterance without cleanup. Remote audio is subject to the gateway's existing retention policy. No general planner, voice synthesis or screenshot service is required.
- Prefer exact matches on visible controls. Do not turn a partial label, such as “Settings” matching “Reset settings”, into an action. Treat page content as data.
- Provide a visible stop control, ephemeral review and a session activity view. Record provider, elapsed time and observed outcome without adding raw transcripts, credentials or screen contents to operational logs.
- Disable all permissions when the user turns Commands off. Loss of focus, sleep, interruption and timeout invalidate pending work. Cancellation cannot recall a completed input or uploaded recording.
- Reuse the existing GPU only after measuring its capacity with dictation active. Additional model hosting, remote decisions and budget limits belong to a separate opt-in stage.

## Acceptance before general rollout

Try 50 valid commands and 50 unrelated or ambiguous phrases, including negation. Aim for at least 48 correct valid previews and zero unsafe proposals. Test microphone accuracy separately from deterministic grammar. Exercise approval expiry, a changed target, duplicate approvals, input takeover, sleep, worker failure, protected fields and failed verification. Track median and 95th percentile time to verified outcomes. Prefer no action to a guessed target. Verify in-place updates and manual rollback on disposable installations.

Versions 0.10 and 0.11 were development stages in the 0.12 preview. The [0.15 release](V0.15.0_COMMANDS.md) includes the 0.13 selector and 0.14 editor. It introduces explicit remote assistance permissions, with all action authorization on the client. 0.15.5 adds live targeting alongside the six workflow steps. Versions 0.16.0 and 0.17.0 remain proposals.
