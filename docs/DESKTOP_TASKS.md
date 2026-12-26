# Autonomous tasks on Windows

## Run a first task

1. Save your OpenAI API key under **System** (stored in Windows Credential Manager), or configure **Gemini** / **Helium** under **Commands → Google AI**.
2. Open **Commands → Controls**, select **OpenAI Vision** (`gpt-6.1-terra` default, or `gpt-6.2-sol` / `gpt-6.3-astra`), and choose **Start assistant** (or press the dedicated Agent Bar hotkey, `Ctrl + Space` by default).
3. Type a request directly into the floating Agent Bar (up to 600 characters) or click **Listen** / hold **F8** to speak it. Short local commands and multi-step cross-app tasks both work seamlessly.
4. Watch the live step readout (`Step N of 30`) and inline result in the bar. High-consequence actions (payments, deletions, and credentials) pause for review. Press **Esc** or click **Stop** to interrupt immediately (or steer with your next message).

## What happens during a task

CtrlSpeak inspects the foreground window and presents up to 150 visible controls. The planner chooses one action. CtrlSpeak checks the proposed target, performs the action and inspects the new screen. The next turn receives the updated controls and previous outcomes. When a control moves before input is sent, CtrlSpeak can refresh the screen twice. It stops if input delivery is uncertain. A completion report needs visible text from the latest observation. Verify consequential outcomes in the app itself.

The assistant can switch to an open app, launch an installed or built-in Windows app, open an HTTPS site, arrange windows across displays (`window`), activate UIA controls, click/double-click/right-click/drag/scroll visually across monitors, zoom 1:1 with `inspect`, jot cross-turn facts with `note`, type multiline and indented text into verified fields, press Windows shortcuts (including Save As and developer hotkeys), or wait for a page to settle. It guards dead-zone coordinates outside connected monitors, blacks out visible password-manager windows before upload, and supports up to 30 steps and three minutes per task. Review prompts expire after 30 seconds. Elevated apps and protected fields are unsupported.

## What leaves the PC

In OpenAI Vision mode, CtrlSpeak captures the stitched virtual desktop (with visible password managers blacked out and CtrlSpeak overlays excluded from capture) and sends the request to the OpenAI Responses API (`store: false`) using your Windows Credential Manager key alongside visible active-window control labels, monitor geometry, and step history. In Gemini mode, **Gemini vision** permits sharing the active window area with Gemini 3.5 Flash-Lite. Helium task turns receive text only.

The CLI uses your existing Antigravity sign-in. There is no automatic switch to a paid API if it fails. The Gemini API route uses Gemini 3.5 Flash-Lite and can make several billable requests, including a final check. The Google AI limit is a local estimate. Decision 2 remains a separate optional control matcher for short commands. Voice transcription follows your speech settings. Typed **Run** skips transcription.

## Implementation and verification

The [Freefall sources](https://github.com/walidboulanouar/freefall/tree/67d375713405aab12cea4bc5eadab121d822af71/src/freefall) provide the action grammar, key normalization, element tables, URL parsing and frame comparison. See [third-party notices](../packaging/THIRD_PARTY_NOTICES.md). CtrlSpeak drives these through its existing Windows accessibility helper, input adapters and floating bar.

The Windows checks use disposable Qt windows and Chrome with local HTML. Model replies and speech are simulated. They exercise the Windows actions and verify the resulting screen. They do not measure live model accuracy or website compatibility.
