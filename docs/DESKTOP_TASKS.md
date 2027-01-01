# Autonomous tasks on Windows

## Run a first task

1. Open **Commands → AI Providers**. Sign in to Codex or Antigravity, or save an agent API key. For **Gemini Free**, choose **Check plan** and check the key’s project in Google AI Studio. Confirm Free Tier in CtrlSpeak only if Google lists that project on the free tier. Use a separate key for a paid project. A legacy Decision 2 session key also needs confirmation for Gemini Free task planning.
2. Rank the routes for automatic selection or pin one. Paid routes require explicit opt-in. On **Commands → Controls**, review the active provider and **Gemini screen sharing**. It starts at **Text only** each session.
3. Choose **Start assistant** or press **Ctrl + Space**. Check that the switch marked **Autonomous tasks** is on. If you saved Helium while Commands was off, wait for the login check, then turn on the switch if needed. The examples fill in the request field for editing and wait for **Run**.
4. Type a request directly in **Controls** or the floating Agent Bar (up to 600 characters). You can also click **Listen** or hold **F8** to speak.
5. Watch the Agent Bar. For a consequential action, check the app, destination and action on the [review card](DESKTOP_SECURITY.md). **Allow once** applies to that step. Enter credentials yourself.

## Follow a task and steer it

The blue indicator follows the current step. **Look** reads the screen, **Plan** requests the next action, **Act** carries it out and **Check** looks for the result. A task can cycle through these phases several times. The clock shows elapsed time. **Step 3 · Action 2/3** means the assistant is on its third decision and the second action in a group of three. The number of steps needed to finish is unknown.

When the pointer target falls on a known display, the bar identifies it. For example, **Clicking · Display 2** tells you where to look. Ask only and Guide show the two reading stages and a **No input** reminder.

Press **Esc** to interrupt. When the button says **Pause**, CtrlSpeak keeps a short conversation so you can type or speak a correction. For example, “Use the other window instead.” When it says **Stop**, the current operation ends. Check what reached the app before continuing. Pausing cannot undo an action that already ran.

## Find out what took time

Open **Commands → Activity** after a request. The last desktop request shows overall time, screen checks, planner calls and time you spent reviewing a step. Other time includes input, settling and, for voice, transcription after you stop speaking. If a batch stopped early, the step list shows how far CtrlSpeak got. A screen change alone cannot prove your goal was met. Check the result in the app.

**Copy timing report** puts the app version, mode, provider, input type, elapsed times, counts, generic step types and result category on the system clipboard. No prompts, spoken text, window names, labels, coordinates, audio, screenshots or model responses are included. Nothing is uploaded by the report feature. Your system may retain or sync clipboard history.

**Clear activity** removes the last timing report and up to eight recent local entries. Turning off Commands also clears them. To reset conversational context use **Clear** in the Agent Bar. Neither button erases clipboard data or provider records.

## Ask about the screen without giving control

Choose **Ask only** in **Commands → Controls** or the Agent Bar with **Autonomous tasks** enabled. Type a question or use **Listen** or **F8**. The switch itself sends nothing. Each question shares a fresh observation with your selected engine, which can consume quota or API credit. OpenAI Vision sees the available monitors. Helium receives text. Gemini follows your session’s screen sharing choice.

**Ask only** accepts an answer or a clarifying question, optionally with visual marks. It cannot click, type, launch programs, move windows or run a workflow, even if a model asks it to. “Explain this screen” also enters this mode. **Esc** cancels a request and keeps the mode on. Choose **End Ask** to clear the conversation and any unfinished question before giving control back. The mode lasts for this assistant session. Normal dictation and separately configured key phrases are independent.

## Continue a conversation

Choose **Earlier** on a reply to revisit up to two previous responses, then **Latest** to return. With the input focused, Alt + Up and Alt + Down move between responses. **Copy** copies just the response you see. Browsing stays local and never repeats actions. Typing or speaking continues the latest exchange. Use the **×** on the reply card to clear it and begin a new topic.

During a Windows voice reply, choose **Talk** to interrupt and use hands-free listening, or hold your command key. Wait for **Listening** before speaking. The short pause lets the previous voice fade. **Esc** cancels. **Type** drops unsubmitted microphone audio and keeps the question.

Up to six recent messages, including your prompts and the assistant’s replies, can be sent to the same selected planner for follow-ups. They expire after 15 minutes of inactivity or a change of provider. A paused task keeps generic action names for context. Previously typed arguments, screen observations and action targets are omitted from the next conversation turn. The next request may still include a fresh screen observation, and your messages may themselves include private content.

## Follow a guide at your own pace

With **Autonomous tasks** enabled, choose **Guide me** in the empty Agent Bar or ask “Walk me through changing the display scale”. The guide can point to one control and explain what to do. You keep the mouse and keyboard. Each request shares current screen context with the selected engine and can use its quota or incur API charges.

- Click the highlighted control yourself. The highlight disappears. Clicking never calls the model or proves the step worked.
- Choose **Next step** to inspect the result or **Check screen** to refresh the current hint. You can also ask a follow-up. A completion needs visible evidence.
- **Back** and then **Forward** review previous text locally. Old positions are never reused. **Check screen** can replace that hint and its later history.
- Choose **End guide** or press **Esc** to leave before asking the assistant to act. A guide holds up to 24 hints in memory and expires after 15 minutes of inactivity.

## How pointers stay aligned

Labels use the display’s scale and avoid nearby controls. The Agent Bar can temporarily shift away from a pointer. Marks have no mouse input of their own. A click, scroll or key outside the bar clears the layer. A guide keeps the hint text and lets you choose **Check screen**.

While a target is marked, CtrlSpeak rechecks its window identity, bounds and visibility roughly three times per second. This uses Windows geometry without taking more images. Moving or covering a window, changing display scale or disconnecting a display can dismiss marks. An app can still rearrange content inside a stationary window without user input. Refresh a guide if its text looks out of date. A highlight by itself cannot verify an app action.

## What happens during a task

CtrlSpeak inspects the foreground window and presents up to 150 visible controls. The planner proposes a step or up to six predictable actions. A batch stops if a different window takes the keyboard. CtrlSpeak checks the proposed target, performs the action and inspects the new screen. The next turn receives the updated controls and previous outcomes. When a control moves before input is sent, CtrlSpeak can refresh the screen twice. It stops if input delivery is uncertain. A completion report needs visible text from the latest observation. Verify consequential outcomes in the app itself.

The assistant can switch to an open app, launch an installed or built-in Windows app, open an HTTPS site, arrange windows across displays (`window`), activate UIA controls, click/double-click/right-click/drag/scroll visually across monitors, zoom 1:1 with `inspect`, jot cross-turn facts with `note`, type multiline and indented text into verified fields, press Windows shortcuts (including Save As and developer hotkeys), or wait for a page to settle. It guards dead-zone coordinates outside connected monitors, blacks out visible password-manager windows before upload, and supports up to 30 steps and three minutes per task. Review prompts expire after 30 seconds. Elevated apps and protected fields are unsupported.

## How a task ends

After input, CtrlSpeak looks for changes in the window that received the action. A video on another screen or two blinking indicators should not unlock a repeated click. A change of pixels alone does not confirm a number, a saved file or successful delivery. A fullscreen claim must match the active window and the named display.

If the planner declares a task complete but the result is unclear, CtrlSpeak can recheck the window locally once for a delayed update. It will not send another planner request or replay the action just to verify that claim. **Result unverified** means you should inspect the app before repeating anything. The task might already have taken effect.

## What leaves the PC

**OpenAI** vision routes can receive the stitched desktop across monitors. **Antigravity** receives text and control labels. **Gemini** receives task text, control labels, window titles and local OCR where available. **Text only** omits images. **Active window** allows an image of the foreground window area, including anything over it. **All screens** allows the virtual desktop and detailed crops. Selecting a narrower scope interrupts a running request. It cannot recall data already sent.

The Gemini choice applies to both Gemini API routes and legacy Decision 2 task planning, including automatic fallback. It does not control other providers. Pin a route if you want to limit which provider receives a request. Decision 2 short-command matching remains separate. Voice transcription follows your speech settings. Typed **Run** skips transcription.

## Check Gemini and paid usage

**Check** looks up the selected Gemini model and verifies that Google lists text generation support. **Test live** requests a short “OK” response. It sends no screen data or task history and can use quota or incur charges. Neither test checks your actual billing tier. CtrlSpeak remembers your Free Tier confirmation for the key in Windows Credential Manager. Recheck the plan if you change billing in AI Studio.

Spend caps and promo credit are local estimates. A paid request needs a working local spend database and enough estimated budget. If storage fails, the affected route pauses. If a response or its usage is lost, check provider billing and adjust your remaining limits before choosing **Reset spend**. Resetting clears the route’s local totals and unresolved request. It does not change charges at the provider.

## How CtrlSpeak protects a screen observation

Opening the Agent Bar or listening can prepare one local image for a full-desktop vision route. CtrlSpeak reuses it once, for at most 2.5 seconds. A monitor or window change invalidates the image. Cancelling, disabling the assistant or changing engines discards any unused image. If fallback changes what a route can see, CtrlSpeak observes the screen again.

CtrlSpeak masks recognized password managers and Windows security windows, including elevated and overlapping ones. It stops when a protected field has focus or the mask cannot be placed reliably. It filters common credential formats from text sent to a planner. These checks cannot detect every secret inside an ordinary document, picture or web page. Hide sensitive content on **both screens** before using vision. Enter sign-in details yourself.

## Implementation and verification

The [Freefall sources](https://github.com/walidboulanouar/freefall/tree/67d375713405aab12cea4bc5eadab121d822af71/src/freefall) provide the action grammar, key normalization, element tables, URL parsing and frame comparison. See [third-party notices](../packaging/THIRD_PARTY_NOTICES.md). CtrlSpeak drives these through its existing Windows accessibility helper, input adapters and floating bar.

The Windows checks use disposable Qt windows and Chrome with local HTML. Model replies and speech are simulated. They exercise the Windows actions and verify the resulting screen. They do not measure live model accuracy or website compatibility.

## Reduce wake phrases from videos or calls

On Windows, open **Key Phrases** and turn on **Pause wake phrases during playback**. The choice is saved on this PC and starts off. Only the passive wake listener pauses. Use **F8**, **Listen** or **Right Ctrl** while sound plays. The independent setting for isolated phrases inside explicit dictation is unchanged.

CtrlSpeak checks the peak level reported for the default Windows multimedia output. It records no playback audio. The meter can register headphones and muted output too. When sound is detected, the listener releases the microphone and drops pending recognition. It waits for quiet and a fresh isolated phrase before resuming. If Windows cannot supply a current level, the badge says **Paused · Output unavailable**. Select a working default sound device or switch off the pause option.

The pause does not perform acoustic echo cancellation. It cannot hear a different speaker, a non-default output, other people in the room or playback below the detection level. A device switch can take a moment to register. Use Strict matching and the noisy-room sensitivity preset for additional isolation.

## Pointer speed and overview detail

Use **Commands → Controls → Pace** between requests. The selection stays on this PC. **Balanced** is the default. **Quick** shortens pointer travel and reduces the image sent for an OpenAI desktop overview. **Precise** makes movement easier to follow and keeps more fine print in that overview, which can increase usage. The other engines change pointer speed only.

The longest edge is capped at 1,600 pixels for Quick, 2,048 for Balanced and 2,560 for Precise. All three cover the same monitors. Closer inspection, local OCR and input checks keep access to the original masked pixels. The ring shows where the pointer arrived. Look at the result in the Agent Bar to see whether the action succeeded.
