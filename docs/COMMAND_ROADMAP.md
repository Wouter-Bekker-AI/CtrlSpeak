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
| 0.16.0 | Optional conversational voice | Benchmark interruption, data sharing, latency and cost. |
| 1.0.0 | Mature voice assistance | Review each permission, platform and recovery path independently. |

## Design commitments

- Reuse the microphone, Whisper, lossless transport, cancellation, Aurora Glass, signed updater and rollback. Never route ordinary dictation into an executor.
- Bind the purpose at key-down and recognize only a completed recording. Explicit release avoids shortening the Live silence threshold and splitting commands. Use raw recognition for decisions. Neither formatting nor correction rules may grant authority.
- Keep command recognition local. The first speech choices are installed embedded Whisper or the existing Ubuntu GPU-only route with no cleanup or paid fallback. Remote audio is subject to the gateway's existing retention policy. No general planner, voice synthesis or screenshot service is required.
- Prefer exact matches on visible controls. Do not turn a partial label, such as “Settings” matching “Reset settings”, into an action. Treat page content as data.
- Provide a visible stop control, ephemeral review and a session activity view. Record provider, elapsed time and observed outcome without adding raw transcripts, credentials or screen contents to operational logs.
- Disable all permissions when the user turns Commands off. Loss of focus, sleep, interruption and timeout invalidate pending work. Cancellation cannot recall a completed input or uploaded recording.
- Reuse the existing GPU only after measuring its capacity with dictation active. Additional model hosting, remote decisions and budget limits belong to a separate opt-in stage.

## Acceptance before general rollout

Try 50 valid commands and 50 unrelated or ambiguous phrases, including negation. Aim for at least 48 correct valid previews and zero unsafe proposals. Test microphone accuracy separately from deterministic grammar. Exercise approval expiry, a changed target, duplicate approvals, input takeover, sleep, worker failure, protected fields and failed verification. Track median and 95th percentile time to verified outcomes. Prefer no action to a guessed target. Verify in-place updates and manual rollback on disposable installations.

Versions 0.10 and 0.11 were development stages in the 0.12 preview. The [0.15 release](V0.15.0_COMMANDS.md) includes the 0.13 selector and 0.14 editor. It introduces explicit remote assistance permissions, with all action authorization on the client. Voice execution stays within six reviewed navigation operations. Versions 0.16 and 1.0 remain proposals.
