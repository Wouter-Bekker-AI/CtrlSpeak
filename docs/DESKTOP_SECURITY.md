# Desktop assistant permissions

## Choose how much control to give

* **Ask only** reads the current screen to answer a question. The executor rejects clicks, keystrokes and action batches in this mode.
* **Guide** shows a step. You operate the app. **Next** or **Check screen** requests another observation. A changed or moved target can require a new hint.
* **Run** lets the assistant operate ordinary Windows apps at your current privilege level. Keep the destination visible, watch the pointer and press **Esc** to interrupt. A physical click can also stop the task. Cancelling cannot undo input that has already reached an app.

Screen text, accessibility labels, images and suggested actions are untrusted. A page can contain instructions designed to make an assistant ignore your request. Treat unexpected requests to paste, open a site, upload, sign in or grant access as a reason to cancel. Use Ask only or Guide to inspect untrusted material.

## When an action needs review

Check the highlighted target, destination app, selected account, recipients, amount and content in the app. Select **Allow once** only if the proposed step matches your intent. **Cancel** or **Esc** stops the task. A task review expires after 30 seconds. If the target changes, start a new request. Enter passwords and verification codes directly.

CtrlSpeak checks for consequential actions using the available button name, tooltip, automation ID, parent label and shortcuts. Examples include sending a message, granting permission, buying, overwriting or deleting, and typing into a detected terminal. The planner can request extra reviews. Its response cannot waive local checks. An action requiring permission must run separately. The executor preflights a batch and rechecks focus and target state while running it. If a later step becomes unsafe it skips the remainder. Earlier steps may already have run.

A window can contain several fields that share one native input handle. CtrlSpeak binds a detected edit to its accessibility identity and window while clicking, typing and submitting. If a browser focuses a nested editor, the current accessibility path must show that it belongs to the selected field. Switching to a different editor interrupts the sequence. After a Tab or a line break, CtrlSpeak checks the destination before continuing. The checks use control identity without reading the typed value.

Keyboard approval is bound to the same foreground window and focused control. Pointer actions use monitor bounds, window identity and current target checks. Moving content, mixed DPI, animations, remote desktops and accessibility providers can all make observations ambiguous. CtrlSpeak may stop and need a new observation. It does not attempt to bypass elevated Windows prompts.

These checks reduce mistakes. They cannot guarantee that an app will interpret Enter safely, identify every unlabeled button, recognize every language, detect a terminal embedded in another app or predict the effects of a site or a shortcut. Keep sensitive workflows under manual control.

## What the planner can see

OpenAI Vision receives a desktop image that can include all monitors. Gemini can receive an active-window image when vision is enabled. Helium uses text and accessibility information. Requests can include your instruction, visible control labels, previous actions, recent conversation and task notes. Audio follows your configured transcription route separately. Depending on the route, providers may process data off the PC and charge for use. Ask only and Guide also use a planner.

Recognized vault and security windows are masked, Windows password fields are guarded and common credential formats are removed from structured text. The image can still contain private documents, notifications, account details, QR codes or secrets that are visible as ordinary pixels. Hide sensitive material on every display before starting. Avoid dictating or pasting secrets into the assistant. An on-device review is not permission to send credentials to a planner.

See [Autonomous tasks](DESKTOP_TASKS.md) for setup, provider selection, follow-up speech and troubleshooting.


## Evidence after input

A stale or misleading completion claim must not initiate another potentially consequential operation. The desktop runner compares masked frames in physical window coordinates, tracks the recipient of background scroll input, and limits its final recheck to local observation. It uses Freefall’s thumbnail helper under the existing MIT notice. Activity records an unverified outcome when a result cannot be corroborated and the dock drops earlier success cards. Window metadata and OCR are still observations of an app. External services can report a different state. Independently check delivery, payment and storage status before repeating an action.
