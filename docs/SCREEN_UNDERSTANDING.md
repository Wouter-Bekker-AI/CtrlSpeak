# Windows screen assistant · 0.15.8

In **Commands**, choose **Start assistant**. The dock says **Microphone off** until you hold F8 or select **Listen** for hands-free speech. Press **Esc** to pause. The dock shows the last phrase briefly. The Activity list keeps the provider, outcome, app and timing without the utterance. The selected speech service may retain submitted audio.

To test without a microphone, type a request next to **Run**. This executes it through the same resolver. The control centre may have focus while typing, so name the intended window, for example “Click File in Notepad”. The separate practice field only previews. If typed input works but speech does not, compare the words on the dock and check **System → Audio input** and **Routing**.

| Try saying | How CtrlSpeak identifies the target |
| --- | --- |
| Click the second result | Counts list rows or links in reading order, preferring a results group. |
| Click the dropdown next to Country | Finds the label and compares spacing and parent groups. |
| Click the gear icon | Uses accessible names, tooltips and automation IDs such as Settings. |
| Click the X in the top right | Compares distance from the active window corner. Close actions can ask for confirmation. |
| Make this window slightly bigger | Adjusts dimensions by about 12% within the display work area. |
| Turn on Daily digest | Checks the switch state and avoids turning it off if already on. |
| Click that again | Looks up the last Windows control by identity in the same window. |
| Go back to the tab I was using | Recalls the tab selected before the assistant last changed tabs. |
| Show numbers, then say Next page separately | Cycles through groups of up to 48 targets. Say the number on the current page. |

## Resolution and execution

1. Windows UI Automation provides labels, IDs, tooltips, parent and sibling information, control roles, state, available interactions and bounds. Local matching prefers the active window, explicit groups and foreground layers. A named app or screen restricts the search.
2. When label sharing is enabled under **Controls**, Decision 2 can choose a reference among up to 32 relevant visible controls in the current window. The request contains the description, roles, filtered labels and short group names. It omits rectangles and field values. Treat labels as potentially private. The API key remains in Windows Credential Manager if saved. The sharing option applies to this session.
3. If needed, Windows OCR reads text from a snapshot locally. Separately enabling vision allows Gemini to receive a request and a single image of the active window area including any overlap. This can include sensitive content. A suggested visual location requires confirmation. There is no continuous screen stream. Both Google options use the configured spending estimate.
4. The assistant rechecks identity and position, invokes the native control or clicks, then checks observable state. “Click sent” alone cannot verify what happened. For a sequence like “Click the Accounts tab then click the Daily digest checkbox then click Details”, the assistant takes a fresh look after each verified change. Up to five explicit steps can run in the same window. An unknown result or different window stops the sequence.

CtrlSpeak works with ordinary visible Windows applications. Elevated windows, custom canvases without accessible controls, obscured controls and complex websites can still fail. This release does not autonomously launch applications, browse an arbitrary site and complete a multi-page search from one goal.

## Source and next experiments

CtrlSpeak uses MIT code from [Freefall’s target resolver](https://github.com/walidboulanouar/freefall/blob/67d375713405aab12cea4bc5eadab121d822af71/src/freefall/live/resolve.py) and [Decision encoder](https://github.com/walidboulanouar/freefall/blob/67d375713405aab12cea4bc5eadab121d822af71/src/freefall/decide/gemini_decisions.py), plus adaptations of [OpenSky](https://github.com/saadkamal/opensky/tree/910c29d84147333782562e6d37d8ab99e618a82f/app/controls). See [licenses and credits](../packaging/THIRD_PARTY_NOTICES.md).

For 0.15.9, compare [ShowUI-2B](https://huggingface.co/showlab/ShowUI-2B) with [UI-TARS-1.5-7B](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B) for UI icons with no accessible label. At two bytes per parameter, weights alone are roughly 4 GB and 14 GB respectively. Actual runtime memory is higher. Measure available memory, hit rate, time to first result and impact on concurrent Whisper dictation using synthetic screens at several DPI settings. The Ubuntu GPU was offline and neither model has been deployed or benchmarked. Keep image processing separate from the speech endpoint and return a proposed region to the desktop for validation.
