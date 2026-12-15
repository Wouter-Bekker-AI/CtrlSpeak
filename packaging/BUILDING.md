# Building CtrlSpeak for Windows and Linux

This is the maintained standard CtrlSpeak packaging path. It produces the
stable filename `dist/CtrlSpeak.exe` on Windows or `dist/CtrlSpeak` on Linux;
it does not install the result, create a desktop
launcher, start a service, deploy an API, or alter firewall policy.

## Prerequisites

Build each artifact on its 64-bit target operating system. PyInstaller does not
cross-compile Windows and Linux executables. Build Linux on the oldest
Ubuntu/glibc release you intend to support because
PyInstaller does not bundle Linux `libc`; a bundle made on a newer distribution
may not start on an older one.

Typical Ubuntu packages are:

```bash
sudo apt install python3-venv python3-dev python3-tk portaudio19-dev \
  libportaudio2 xclip libx11-6 libxtst6 libxinerama1 libxrandr2 libxi6 \
  xvfb libgl1 libegl1 libopengl0 libx11-xcb1 libxkbcommon-x11-0 \
  libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
  libxcb-render0 libxcb-render-util0 libxcb-shape0 libxcb-shm0 libxcb-sync1 \
  libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1
```

Create a clean environment and install Python dependencies:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows use a clean 64-bit Python environment and the equivalent commands:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use `python -m pip install -r requirements-dev.txt` instead when running the
tests or static analysis. OpenCV is not needed. Verify packaging in a clean
environment.

The 0.9.0 desktop uses PySide6/Qt Quick through
`PySide6-Essentials==6.8.3`. Install the pinned binding from
`requirements.txt`; do not mix PyQt or a second Qt binding into the build
environment. QML and graphical assets are local package resources, not a
downloaded web interface. Tk remains available only for the isolated Linux
clipboard compatibility adapter, not as a management-window fallback.

`xclip` is preferred for clipboard-preserving paste and automatic active-field
edit capture, but is not a hard runtime prerequisite. When it is absent, the
included tkinter runtime provides a withdrawn Tk/X11 clipboard fallback with
Unicode/multiline staging, selection-event servicing, and prior-text
restoration. If neither provider can access the active X11 display, CtrlSpeak
reports actionable `DISPLAY`/tkinter guidance; only plain single-line ASCII can
use direct typing. PortAudio and a working desktop input source are required
for recording. Ubuntu GNOME may require AppIndicator/legacy tray support before
the tray icon is visible.

The global hotkey and injection path requires an X11 session. At the Ubuntu
sign-in screen choose **Ubuntu on Xorg**. Native Wayland is intentionally
reported as unsupported.

## Build

From the project root:

```bash
python -m utils.build_exe
```

The helper selects `packaging/CtrlSpeak_v0.7.spec`. This maintained spec retains
its historical filename; the app and artifact versions come from
`utils/version.py`, not the spec filename. The equivalent direct commands are:

```bash
python scripts/fetch_patch_tool.py
pyinstaller --noconfirm --clean packaging/CtrlSpeak_v0.7.spec
```

The one-file spec uses `console=False`, includes the native icon and shipped
test-audio/video/text assets, collects the Whisper/CTranslate2/HTTP runtime data,
includes the shared UI-state/audio-cue helpers, includes the X11
`pynput` and Linux `pystray` backends, and explicitly excludes the irrelevant
platform input adapter. Whisper weights and Linux system CUDA/cuDNN libraries
are not bundled. Dictation gesture, segmentation, runtime, integration and pure
health-check modules are explicitly included in the maintained spec. Runtime
feedback cues are synthesized; the historical `loading.wav` is not packaged.
Qt's PyInstaller hooks collect its native runtime. The spec also includes
`ui/aurora`, `assets/aurora`, and the applicable Qt/PySide license texts. Check
the frozen application, not just Python imports, for missing QML modules,
platform plugins, artwork or graphics libraries.

Expected artifact:

```bash
test -x dist/CtrlSpeak
file dist/CtrlSpeak
```

Do not claim release readiness from a successful PyInstaller command alone.
Run the source/headless checks and the physical desktop checklist in
`docs/TESTING.md` against the exact artifact.

## Uninstalled desktop and AppStream metadata

`packaging/linux/ctrlspeak.desktop` is a template. Its executable and icon
placeholders must be replaced with absolute paths. The following is an example
of a user-local installation; do not run it as part of the build:

```bash
install -Dm755 dist/CtrlSpeak \
  "$HOME/.local/opt/ctrlspeak/CtrlSpeak"
install -Dm644 assets/icon.png \
  "$HOME/.local/share/icons/hicolor/128x128/apps/ctrlspeak.png"
sed \
  -e "s|@CTRLSPEAK_EXECUTABLE@|$HOME/.local/opt/ctrlspeak/CtrlSpeak|g" \
  -e "s|@CTRLSPEAK_ICON@|$HOME/.local/share/icons/hicolor/128x128/apps/ctrlspeak.png|g" \
  packaging/linux/ctrlspeak.desktop \
  > /tmp/ctrlspeak.desktop
desktop-file-validate /tmp/ctrlspeak.desktop
install -Dm644 /tmp/ctrlspeak.desktop \
  "$HOME/.local/share/applications/ctrlspeak.desktop"
```

The AppStream source is
`packaging/linux/io.trueai.ctrlspeak.metainfo.xml`. Validate it when
`appstreamcli` is available:

```bash
appstreamcli validate --no-net packaging/linux/io.trueai.ctrlspeak.metainfo.xml
```

No launcher or metadata has been installed merely because these templates are
present in the repository.

## Linux CUDA boundary

CPU is the default. CtrlSpeak detects `libcuda.so.1` and asks CTranslate2
whether a CUDA device is usable. The Linux app does not install NVIDIA
drivers, CUDA, cuDNN, modify loader configuration, or change system services.
Provide a driver/runtime combination compatible with the installed
CTranslate2 build, then use **Recheck system CUDA** or:

```bash
python main.py --download-cuda-only
```

On Linux that command is a readiness check only. It exits non-zero with an
actionable message if the system runtime is not usable.

## Known desktop limitations

- Native Wayland global hotkeys and injection are unsupported.
- X11 Ctrl+A/C feedback cannot read every toolkit/control and treats the
  selected field as the complete final transcript.
- Non-text clipboard data is preserved by avoiding clipboard replacement;
  Unicode/multiline injection then requires the operation to stop.
- Tray visibility depends on the desktop shell's indicator support.
- A one-file PyInstaller program extracts to a temporary runtime directory on
  launch and cannot start when that extraction location is mounted `noexec`;
  persistent state still goes only to the XDG CtrlSpeak directory.

## Stable cross-platform packaging and updates

On Windows the same maintained specification produces `CtrlSpeak.exe` with
`console=False`; the executable does not have a console window. Windows version
resources identify the current release's product/file version. The historical v0.2-v0.6
specs remain in the repository for reproducibility but are no longer selected
by the standard build helper. The Watcher option remains Windows-only and does
not use the standard CtrlSpeak updater identity.

The v0.7.1 native-audio safety and v0.7.2 dismissal contracts remain mandatory.
v0.7.3 additionally requires packaged correction-dialog reachability, branded
recording/processing artwork, and a real Windows **Copy last transcript** paste
check; a successful build or metadata health receipt proves none of those
native behaviours. Perform the real-microphone, cues-enabled right-Ctrl stress
pass, Windows event-log check,
and panel show/hide/reopen pass in `docs/TESTING.md` against the exact one-file
candidate before publishing it.

For 0.8.0, `--health-check-file <path>` also runs bounded pure dictation checks
and reports `dictation_modes.ok`, `integration_import`, `gesture_recognizer`,
`pcm_bit_perfect`, `mute_capture_gate` and `delivery_epoch_guard`. These checks
use synthetic in-memory PCM and fake adapters: no capture/request threads,
microphone, keyboard hook, text insertion, real desktop target or paid provider
is started. A failed self-test exits non-zero and cannot count as a healthy
build. The Windows and Linux release jobs require this evidence before signing.
This proves bundling and pure safety logic, not real microphone quality,
AnyDesk delivery, global shortcut compatibility or live end-to-end latency.

Current packaged health also checks the simulation-only keyboard guide, the
0–100/dBFS meter formatter and stable Windows gesture identity. For Aurora
Glass, run the Qt verifier:

```bash
python scripts/verify_aurora.py
```

On headless Linux, use `xvfb-run -a python scripts/verify_aurora.py`. Add
`--output-dir <directory>` to retain screenshot evidence. This replaces the
three Tk control-centre, Guide and meter verifiers for current GUI acceptance;
use an isolated profile and no microphone or global hook. Offscreen or Xvfb
success does not establish physical Windows/X11 input behavior. See
[test coverage and physical checks](../docs/TESTING.md).

The build helper stages the hash-pinned Xdelta tool and license from the
[vendored upstream archives](vendor/xdelta3/README.md) using
`scripts/fetch_patch_tool.py` (the filename is historical; staging is offline).
The packaged health command additionally
executes a bounded native encode/decode roundtrip and requires
`differential_updates.ok` and `byte_identical`. No runtime network download of a
decoder is permitted. CI generates patches from recent signed bases before
signing the additive manifest entries, and roundtrip-verifies full output hashes.
Published assets are the original five plus declared `.vcdiff` files; audit them
with `scripts/release.py verify --exact-assets`. See `docs/V0.8.2_RELEASE.md`.

Release assets use platform-qualified names, but an installed standard copy is
always `CtrlSpeak.exe` on Windows or `CtrlSpeak` on Linux. The signed updater
replaces that stable filename only after explicit user approval, full size and
SHA-256 verification, and a detached helper handoff. Runtime settings, models,
CUDA files, logs, corrections, and update journals remain under the per-user
CtrlSpeak application-data directory.
