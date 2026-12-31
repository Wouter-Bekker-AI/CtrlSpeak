# Qt for Python and Qt Quick

Aurora Glass uses unmodified Qt 6.8.3 and PySide6 6.8.3 shared libraries from
the Qt Project's official `PySide6-Essentials` wheels. Essentials contains the
Qt Quick, Controls, Widgets and SVG modules used by this interface; unrelated
Addons are not a runtime dependency. These components remain under their
upstream licenses, including LGPL-3.0-only; CtrlSpeak's license does not
replace them. Copyright belongs to The Qt Company Ltd. and the respective
upstream contributors. The LGPLv3 and corresponding GPLv3 texts are included
under `licenses/qt` in the application bundle and `packaging/licenses/qt` in
source.

- Qt source for this version: https://code.qt.io/cgit/qt/qtbase.git/?h=v6.8.3
- Qt Quick/QML source: https://code.qt.io/cgit/qt/qtdeclarative.git/?h=v6.8.3
- PySide/Shiboken source: https://code.qt.io/cgit/pyside/pyside-setup.git/?h=v6.8.3
- Upstream module and third-party notices: https://doc.qt.io/qt-6.8/licenses.html
- Qt for Python licensing: https://doc.qt.io/qtforpython-6/licenses.html

The source distribution includes the build specification and dependencies;
the application can be rebuilt with a compatible modified Qt/PySide library.
These libraries are dynamically loaded, not statically linked into CtrlSpeak.
Nothing in CtrlSpeak's terms restricts modification of these libraries or
reverse engineering to debug those modifications.

# Differential-update tool

CtrlSpeak includes an unmodified Xdelta 3.2.2 executable by Joshua MacDonald,
copyright (C) Joshua MacDonald, under the Apache License, Version 2.0.

Source and release: https://github.com/jmacd/xdelta/tree/v3.2.2

The corresponding upstream license is bundled as `tools/xdelta3/LICENSE`.
Builds stage the original archives and license from
`packaging/vendor/xdelta3/` and verify the archive, executable and license
against SHA-256 pins in `utils/delta_tools.py`. CtrlSpeak's release signature
then covers the application containing this tool. No tool is fetched from
the internet during the build's tool-provisioning step or an installed update.

Other bundled components retain their respective upstream licenses.

## Freefall (walidboulanouar)

https://github.com/walidboulanouar/freefall/tree/67d375713405aab12cea4bc5eadab121d822af71
Source files src/freefall/audio/vad.py, capture/gate.py, act/mapping.py, act/windows.py, src/freefall/elements.py and clients/windows/src/uia.rs.
The label cleaner, AX scoring and ordinal matching from src/freefall/live/resolve.py and the request encoder from src/freefall/decide/gemini_decisions.py are copied from Freefall. The Windows element identity and action selection are adapted from its UIA implementation.
For desktop tasks CtrlSpeak also ships commands.py, draw.py (parser dependency), act/keys.py, elements.py, open_links.py and tlds.py from src/freefall at this revision. The frame difference function in utils/freefall/observation.py comes from live/agent.py. The task runner adapts the observe, dispatch, settle, repeat detection and completion flow in brain/loop.py to CtrlSpeak's Windows controller and Qt interface.
The read-only guide uses the vendored Freefall step command parser for numbered pointers.
CtrlSpeak uses the voice activity detector and adapts the image helpers and coordinate mapping under utils/freefall.

MIT License

Copyright (c) 2026 Freefall contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


## Freefall (tonyd2wild)

https://github.com/tonyd2wild/freefall/tree/b0f159b286657867ec55bdec480d5f6440070e80
The pointer motion and click ripple in the Qt overlay adapt app/overlay.html and app/overlay.js.

MIT License

Copyright (c) 2026 Tony (tonyd2wild)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


## OpenSky

https://github.com/saadkamal/opensky/tree/20b21ac (and earlier revision 910c29d84147333782562e6d37d8ab99e618a82f)
CtrlSpeak adapts the C# UI Automation state and invocation code in app/controls/windows.js,
ports the number selection and layout from app/controls/numbers.js and scroll verification
from app/controls/outcome.js, and adapts pre-batch action validation, lively-surface pixel
guarding, and non-covering callout placement/contrast halos from app/commands.js,
app/controls/guard.js, app/label.js, and app/label.css to Python and Qt.
OpenSky’s app/coach.js informed the design of the independently implemented user-paced guide,
app/codex.js and app/providers.js informed CtrlSpeak’s read-only Codex CLI adapter and
API-key prefix validation, and app/paste.js and app/input-guard.js informed CtrlSpeak’s
clipboard-sequence-guarded paste restoration and popup/child-HWND focus settle handling.

MIT License

Copyright (c) 2026 Saad Kamal and Opensky contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
