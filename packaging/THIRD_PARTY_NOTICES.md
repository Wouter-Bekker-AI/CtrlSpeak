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
