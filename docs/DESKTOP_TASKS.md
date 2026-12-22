# Autonomous tasks on Windows

## Run a first task

1. Open **Commands → Start assistant**. Under **Google AI**, choose **Install & sign in** or **Set up CLI**, then **Enable Helium** once. Your choice is remembered across restarts. Wait for **SAVED · ON** before using Helium. You can also configure a Google AI key. If both are present, Helium takes priority.
2. On **Controls**, check **Autonomous tasks**. The checkbox names the planner. This setting lasts for the session. **Gemini vision** is optional.
3. Type “Task, go to the Guide tab in CtrlSpeak” next to **Run**. Choose **Run** and watch the floating bar. Use the word “Task” to explicitly request a model. Short local commands still work.
4. In another app, hold F8, say “Open Chrome, go to property24.com and search for houses in Pretoria”, then release. You can also use **Listen**. A website's layout, cookie banners and login requirements can affect the result.
5. Watch the step count and pointer. Check any review prompt before approving it. **Esc** or **Stop** interrupts the task. It cannot reverse actions already taken.

## What happens during a task

CtrlSpeak inspects the foreground window and presents up to 150 visible controls. The planner chooses one action. CtrlSpeak checks the proposed target, performs the action and inspects the new screen. The next turn receives the updated controls and previous outcomes. When a control moves before input is sent, CtrlSpeak can refresh the screen twice. It stops if input delivery is uncertain. A completion report needs visible text from the latest observation. Verify consequential outcomes in the app itself.

The assistant can switch to an open app, launch a Start menu app by its name, open an HTTPS site, activate a control, type into a verified field, press common shortcuts, scroll, wait for a page or use a visual target. It can ask for clarification or stop when an app changes unexpectedly, a step repeats or the result cannot be confirmed. A task has up to 16 steps and three minutes. Review prompts expire after 30 seconds. Elevated apps and protected fields are unsupported.

## What leaves the PC

The model receives the request, app names, visible labels and groups, screen positions, control states, relevant step history and local OCR when needed. This information can contain private text. Windows captures images during tasks for local comparisons. The **Gemini vision** switch permits sharing the active window area, including overlapping content, with Gemini on API turns. Helium task turns receive text only.

The CLI uses your existing Antigravity sign-in. There is no automatic switch to a paid API if it fails. The Gemini API route uses Gemini 3.5 Flash-Lite and can make several billable requests, including a final check. The Google AI limit is a local estimate. Decision 2 remains a separate optional control matcher for short commands. Voice transcription follows your speech settings. Typed **Run** skips transcription.

## Implementation and verification

The [Freefall sources](https://github.com/walidboulanouar/freefall/tree/67d375713405aab12cea4bc5eadab121d822af71/src/freefall) provide the action grammar, key normalization, element tables, URL parsing and frame comparison. See [third-party notices](../packaging/THIRD_PARTY_NOTICES.md). CtrlSpeak drives these through its existing Windows accessibility helper, input adapters and floating bar.

The Windows checks use disposable Qt windows and Chrome with local HTML. Model replies and speech are simulated. They exercise the Windows actions and verify the resulting screen. They do not measure live model accuracy or website compatibility.
