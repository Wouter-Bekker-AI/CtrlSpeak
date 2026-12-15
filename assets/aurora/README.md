# Aurora Glass artwork

`ribbon-loop.png` is original generated artwork made for CtrlSpeak's approved
Aurora Glass v0.9.0 concept. Its transparent ribbon derives from the selected
concept image, with all text, controls and microphone removed. QML supplies
all actual labels, actions and native controls. The image is decorative; it
never reports microphone activity. Motion stops when hidden or reduced motion
is selected, and muted/paused states suppress decorative motion.

`microphone-tile.png` combines an original blue gradient tile with the alpha
silhouette of the existing `assets/icon.png`. The project's microphone shape
is preserved, rendered white within the blue tile for legibility at small sizes.
The SVG outline symbols were drawn for this UI; their adjacent labels remain
native accessible controls.

`ribbon-stage.png` is a procedural alternate ribbon render retained as a static
fallback design asset. No external font is bundled. The UI uses Segoe UI on
Windows and DejaVu Sans on Linux with Qt's normal fallback handling.
