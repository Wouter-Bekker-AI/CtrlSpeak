# CtrlSpeak testing playbook

Run commands from the repository root using Python 3.11 or 3.12 in a virtual
environment with `requirements-dev.txt` installed. The required core suite
is headless and performs no model
download, desktop installation, service operation, or firewall change.

## Aurora Glass candidate checks

0.9.0 uses PySide6 and Qt Quick for the desktop. Test the actual Qt entry path,
Python bridge and QML windows, rather than treating legacy Tk construction as
proof that Aurora works. Use a temporary profile, fake controller/provider
responses and no real microphone or global hooks for automated GUI checks.

Check that one main-thread Qt application owns all windows, worker results use
queued dispatch, stale generations are ignored, and closing or hiding a panel
does not stop dictation. Exercise Capture, Guide, Transcription, Routing,
Corrections, Updates and System, first-open/reopen, resizing, keyboard focus,
reduced motion, contextual session recovery, update button states and teardown.
Live's Windows-only opt-in and source-mode install refusal must remain visible.

Run the native Qt verifier after the headless suite:

```bash
python scripts/verify_aurora.py
python -m pytest -q tests/core/test_qt_setup.py
```

On headless Linux use `xvfb-run -a python scripts/verify_aurora.py`; optional
`--output-dir <directory>` saves screenshots for inspection. This is the
current replacement for the Tk control-centre, Guide and meter verifiers.
The setup test file includes a real offscreen Qt subprocess for responsive
progress, cancellation and terminal-state validation, plus headless saved-mode
and selected-model checks. Download workers and physical devices are not used.
`QT_QPA_PLATFORM=offscreen` can support deterministic Qt rendering and bridge
checks on Linux. A real X11 session or Xvfb is needed for window-system geometry
checks. Neither is evidence of a physical global shortcut, microphone, native
Windows wake event, remote-field receipt or installed update. Packaged health
commands must retain a headless path and verify the GUI modules/assets without
opening the user's application or contacting a provider.

Candidate commands and measured results belong in the
[0.9.0 verification record](V0.9.0_RELEASE.md). Historical test filenames below
can retain `midnight` or version labels where they cover preserved contracts;
they are not a second UI implementation or a reason to keep a Tk fallback.

## GPU S1 cleanup acceptance

Run `tests/core/test_gpu_cleanup.py` and service `tests/test_gpu_cleanup.py`,
plus the complete core and Linux service suites. On Windows, use a fresh
project-local `--basetemp` if the legacy OS pytest directory is inaccessible.

Cover opt-in/default-off, preference persistence, forwarding, worker auth and
no OpenAI-key forwarding, corrections, strict metadata, invalid/truncated
output, timeout/cooldown, queue bypass and preservation of successful ASR.
Linux shell-runtime tests must run on Linux. Use actual CUDA inference for
GPU cleanup on/off, OpenAI/Tiny bypass, worker-offline fallback, and S1 failure.
Verify the correction inventory, actual offload, saved checkbox, installed
signed update and absence of gateway CPU S1. Retain the native audio,
clipboard and dismissal regression obligations below.

## Required headless checks

```bash
python scripts/fetch_patch_tool.py
python scripts/run_bounded_tests.py --timeout 180 -m core_headless
python -m compileall main.py utils scripts tests server/whisper_transcription
git diff --check
```

The runner isolates configuration and temporary state, enforces a hard
deadline and reaps the process tree. Run one local test-suite process at a
time. A native GUI verifier must use an isolated profile, never the installed
app. CI also runs the native Aurora verifier on Windows and Xvfb on Linux.
These are not physical hotkey/microphone tests.

On Windows, `python scripts/verify_windows_resume.py` exercises the tray
startup path with real input hooks and simulated power messages. It does
not put the PC to sleep. See the [wake recovery acceptance check](V0.8.8_RELEASE.md#verification-and-manual-acceptance)
for the separate physical hibernation test.

The core marker covers:

- XDG configuration paths and user-only persistence permissions.
- explicit embedded/API selection and pinned runtime configuration.
- configurable HTTP(S) URLs, optional bearer auth, API transcription IDs, and
  final-text feedback routing.
- tray-accessible, authenticated known-word correction submission with
  user/global scope and non-blocking UI dispatch.
- secure Windows Credential Manager persistence/forget behavior without
  writing the OpenAI key to application settings.
- the shared UI phase state machine, sanitized provider snapshots,
  accurate dBFS calculation/smoothing, duration formatting, and rejection of
  arbitrary server error text.
- audio-cue volume/mute persistence and bounded gain application without
  changing pitch or retaining recording content.
- the simulated keyboard guide, 0–100/dBFS readout persistence, Windows key
  identity and dictation lifecycle/delivery guards.
- both provider-preference cascades, single-provider routes, quota fallthrough,
  and cached/circuit-broken fast failure for an offline Ubuntu GPU worker.
- ordered output-language validation, settings migration, API propagation, and
  refusal of out-of-policy API responses.
- exact-only local correction persistence.
- observer-only bare Enter handling with no suppression, replay, or duplicate.
- lazy Linux/Windows input routing and X11/Wayland capability reporting.
- preferred-xclip and no-xclip tkinter clipboard restoration/injection behavior,
  including Unicode/multiline selections and unavailable-display errors.
- Linux CUDA driver routing without Windows loader calls.
- v0.7 PyInstaller, native icons, desktop launcher, and AppStream metadata.
- preservation of historical specs while the standard helper selects v0.7.
- strict semantic versions and exact product/platform/architecture selection.
- Ed25519 manifest verification, immutable release URLs, size and SHA-256 checks.
- resumable bounded downloads, Range validation, cancellation, and oversize refusal.
- update-operation generation IDs and stale worker-event rejection.
- external replacement health confirmation and automatic rollback with dummy files.
- settings schema migration, atomic writes, per-field salvage, and backup.
- stable v0.7 Windows/Linux packaging and release-manifest tooling.

Focused commands:

```bash
python -m pytest -q tests/core/test_linux_platform.py
python -m pytest -q tests/core/test_linux_models.py
python -m pytest -q tests/core/test_packaging_v04_linux.py
python -m pytest -q tests/core/test_config_paths.py
python -m pytest -q tests/core/test_transcription_backend.py
python -m pytest -q tests/core/test_ui_state.py
python -m pytest -q tests/core/test_audio_cues.py
python -m pytest -q tests/core/test_midnight_visual_contract.py
python -m pytest -q tests/core/test_correction_dialog_lifecycle.py
python -m pytest -q tests/core/test_overlay_brand_artwork.py
python -m pytest -q tests/core/test_system_cli.py
python -m pytest -q tests/core/test_languages.py
python -m pytest -q tests/core/test_feedback_capture.py
python -m pytest -q tests/core/test_local_corrections.py
python -m pytest -q tests/core/test_update_manager.py
python -m pytest -q tests/core/test_update_helper.py
python -m pytest -q tests/core/test_release_tools.py
```

The tests stub optional GUI/audio packages during headless collection. Passing
them does not prove that the host has X11, PortAudio, a tray backend, or working
Whisper native libraries.

## v0.7.3 correction, overlay-brand, and clipboard gates

When changing the correction dialog, overlay artwork or clipboard path:

1. Run the correction-dialog UI contract, overlay-brand-artwork, and feedback
   capture suites. Confirm the correction form uses the current Aurora Glass styles,
   sizes to the active monitor work area, exposes a scrollable body, and keeps
   its status and actions outside that viewport.
2. On Windows at 100%, 125%, 150%, and 200% scaling, open **Submit
   correction…** on each monitor and reduce the window to its minimum size.
   Reach both phrase fields, user/global scope, **Hide**, and **Submit
   correction** by pointer and keyboard; verify Escape, Ctrl+Enter, and Alt+S.
3. Submit a valid user-scoped rule to the configured gateway and verify the
   background request leaves the UI responsive, reports success, clears the
   fields, and makes the rule active. Exercise empty, unchanged, unauthorized,
   offline, stale-completion, and repeated-open paths without logging rule text
   or credentials.
4. Exercise the exact packaged executable through recording and processing.
   Both capsules must render the proper CtrlSpeak microphone asset at supported
   scale factors; it must remain present through animation and must not revert
   to the former generic line-drawn microphone.
5. Produce a successful transcript, use **Copy last transcript**, and paste into
   Notepad and a browser field. Repeat after brief clipboard contention and with
   Unicode/multiline text. The tray must report success only when read-back
   matches, and no pointer-sized Win32 handle may be truncated on 64-bit Windows.
6. Re-run the v0.7.1 native-audio and v0.7.2 dismissal gates against the same
   one-file candidate. The correction-dialog and clipboard fixes must not start
   a second hotkey listener, block recording, expose transcript data, or change
   Quit/hide semantics.

## v0.7.2 panel-dismissal regression gates

When changing panel dismissal, focus or tray lifecycle:

1. Run the deterministic tray and current visual-contract tests. They
   must verify the visible quick-panel and control-center hide actions, Escape,
   idempotent close, and the native tray's static Show/Hide toggle label.
2. Open the quick panel from the packaged tray. Confirm **Hide panel**, Escape,
   and **Show / hide quick panel** in the native menu each dismiss only the
   panel and leave the tray/hotkey process alive.
3. Move focus through every quick-panel control with keyboard and pointer.
   After dismissal, reopen it repeatedly and confirm exactly one responsive
   panel exists.
4. Open the full control center. Confirm **Hide to tray** remains visible in its
   persistent header on every page and is also present on System. Hide and
   reopen it without changing backend, route, microphone, or update state.
5. Record and transcribe before and after hiding both surfaces. Confirm that
   hide never invokes Quit, interrupts capture, or changes the v0.7.1 native
   audio-safety guarantees.
6. Repeat against the exact one-file Windows candidate and on Ubuntu/X11 where
   its tray backend is supported. Inspect logs for cross-thread GUI access,
   duplicate-window, or native tray errors.

## v0.7.1 native-audio regression gates

v0.7.0 passed the headless and packaged metadata checks but could still crash
inside `_portaudio` when right Ctrl started recording. The recorder and the new
recording-start cue could initialize separate PyAudio managers concurrently;
PortAudio's process-global Windows host state is not safe across those competing
lifecycles. The failure is a native access violation and therefore bypasses
Python exception handling and application logs.

When changing capture, native cues or PortAudio ownership:

1. Run the deterministic audio-lifecycle tests. A guarded fake backend must
   reject any second PortAudio initialization or termination while capture is
   live. Cover start, normal release, cancellation while the recorder lingers,
   and shutdown.
2. Confirm cue delivery failure cannot prevent microphone capture and that
   cancelling a session cannot detach a still-live recorder or allow an old
   generation to clear newer state.
3. On Windows with a physical/default microphone, run at least 50 right-Ctrl
   press/release cycles with cues enabled, including rapid presses and
   cancellations. The process must remain alive and responsive.
4. Repeat that stress pass against the exact one-file `dist/CtrlSpeak.exe`, not
   only source mode. Inspect the matching Windows Application event-log window;
   there must be no Application Error/WER entry for `CtrlSpeak.exe`,
   `_portaudio*.pyd`, or exception `0xc0000005`.
5. Repeat with cues muted and with the output device unavailable. Recording
   must remain usable, and shutdown/startup must remove bounded stale recording
   files without retaining audio content.

For current UI construction and screenshot checks, use
`scripts/verify_aurora.py` with its isolated fixtures. Historical Midnight Signal
screenshots and Tk harnesses do not certify the Qt Quick application. Synthetic
provider/timing values belong only to explicit verifier fixtures and must never
be substituted into the real interface.

## Physical Windows desktop acceptance

Run these checks against both source and the exact packaged
`dist/CtrlSpeak.exe` at 100%, 125%, 150%, and 200% display scaling where
available:

1. Open CtrlSpeak from the stable filename. Confirm the tray and control center
   show the exact candidate version, render Aurora Glass cleanly, remain
   readable at the supported scales, and expose visible keyboard focus.
2. Left-click the tray icon and verify the branded quick surface; right-click
   and verify the dependable native fallback menu. Exercise Open control
   centre, Copy last transcript, Submit correction, gateway refresh, Check for
   updates, mute/volume, and Quit. Disabled actions must look and behave disabled.
3. Hold right Ctrl on each connected monitor. Confirm the slim recording capsule
   appears on the active monitor without taking focus, its timer advances, the
   waveform and mic level react to the microphone, and silence settles at the
   documented floor rather than displaying fake activity. Recording-start
   feedback must not crash, stall, or race the input stream.
4. Release right Ctrl. Confirm the capsule transitions to its processing
   animation. It must not show providers arranged around the
   microphone or claim a provider before a result arrives.
5. Complete a direct GPU request and a controlled fallback request. Confirm the
   success state names only the provider returned by `provider_used`; the route
   view orders real attempts and labels probe, attempt, inference, and total
   routing durations separately. Missing values show unavailable, never sample
   numbers.
6. Exercise recording, processing, success, cancelled, microphone error,
   provider error, and exhausted-route states. Confirm overlays dismiss
   predictably and do not leave the listener, sound, or WAV running.
   Start a second dictation during the prior terminal acknowledgement and
   confirm the old dismissal timer cannot close the new capsule. Cancel while
   a recorder is flushing and confirm a new generation remains blocked until
   that recorder really exits.
7. Adjust cue volume, mute, and reduced-motion preferences; restart and verify
   persistence. Listen through headphones at a conservative system level and
   confirm the short finite processing cue has no harsh full-scale attack,
   discontinuity, pitch shift, loop, or overlapping orphan playback.
8. Navigate the control center without a mouse. Confirm logical focus order,
   readable state text independent of colour, no clipped labels, Escape/close
   behaviour, and that reduced motion removes nonessential continuous motion.
9. Confirm Copy diagnostics, UI state snapshots, and tray detail contain
   no transcript text, audio, API key, bearer token, correction phrase, header,
   or clipboard data. A correction-dialog failure must show only its bounded,
   fixed-category guidance; its log records the exception category and outcome,
   never raw gateway/validation detail or submitted phrases. The private
   dictation audit is distinct and can contain transcript text.
10. Quit during a deliberately blocked provider request. Shutdown must return
    after its bounded wait, attempt exact-path WAV cleanup, and remove any file
    that remained locked when CtrlSpeak next starts under its single-instance
    lock.

## Opt-in embedded integration

This suite downloads/loads model assets and starts the legacy local server:

```bash
CTRLSPEAK_RUN_FULL_TESTS=1 python scripts/run_bounded_tests.py --timeout 180 -m full_gui
```

Combined run:

```bash
CTRLSPEAK_RUN_FULL_TESTS=1 python scripts/run_bounded_tests.py --timeout 180
```

Run it only in an environment intentionally provisioned for the model and
network test. It does not exercise a physical global hotkey or active third-party
application.

## Physical Ubuntu/X11 acceptance checklist

These checks must be performed by the release parent/operator against the exact
source environment and again against `dist/CtrlSpeak`:

1. Sign into **Ubuntu on Xorg** and confirm `echo "$XDG_SESSION_TYPE"` reports
   `x11` and `DISPLAY` is set.
2. Start CtrlSpeak and verify the Aurora Glass management window and tray
   surfaces. Confirm
   **Open control centre** reopens/raises the single management window,
   **Submit correction…** creates an immediately visible gateway rule, and
   **Quit** stops the listener/tray cleanly.
3. Select a real microphone, hold right Ctrl, speak, release, and confirm the
   recording/transcribing capsule behaves as documented and the WAV is removed
   from the XDG temp directory after processing.
4. In embedded CPU mode, verify the existing `small` model downloads/loads from
   the XDG model directory and inserts text in at least a GTK text field, a web
   browser field, and a terminal. Record unsupported controls honestly.
5. Configure the intended LAN API URL (do not hardcode it), with and without its
   optional token as appropriate. Verify the returned ID is retained and a
   changed final field is sent to `/v1/transcriptions/{id}/feedback`.
6. With `xclip` available, put plain text on the clipboard, inject/capture once,
   and confirm the prior text returns. Repeat without `xclip` using
   Unicode/multiline clipboard and transcript text; confirm the Tk fallback
   remains invisible and restores the prior text. Put image/non-text data on
   the clipboard and confirm CtrlSpeak avoids overwriting it.
7. Edit an injected field. Verify Shift+Enter does not consume feedback, then
   bare Enter reaches the target exactly once while changed text is submitted.
8. Log into a native Wayland session and verify CtrlSpeak reports the Xorg
   requirement without crashing; do not record the global workflow as working.
9. If Linux GPU support is in release scope, provision compatible NVIDIA,
   CUDA/cuDNN, and CTranslate2 dependencies externally, use **Recheck system
   CUDA**, and compare a real CPU/GPU transcript. CtrlSpeak must not install or
   alter those system components.
10. Validate the manual `.desktop` result and icon only after placeholder
    replacement. Confirm no launcher was installed by the build itself.

## Packaged updater acceptance

The updater cannot be proven end to end by source-mode unit tests. Against the
exact signed artifacts on clean Windows and Ubuntu/X11 hosts:

1. Use an isolated copy of the prior signed release under the stable filename
   and confirm the tray/control center show the prior version.
2. Verify the signed target and exact public asset set, including all declared
   patches. Use a controlled release fixture for negative-path tests.
3. Check for the update from the GUI, inspect version/size, download, and confirm
   the UI remains responsive.
4. For an exact patch base, check that the patch is selected and the locally
   reconstructed target is bit-identical. Also exercise verified full fallback.
   Restart the isolated copy and verify the same path reports the candidate
   version while settings, models, CUDA files and corrections remain intact.
5. Interrupt and resume a download; confirm the final artifact hash matches the
   signed manifest.
6. Test offline, GitHub rate-limit, corrupt signature, wrong hash, and unwritable
   install-location messages without closing the current app.
7. Use a deliberately non-healthy candidate in a controlled test release and
   confirm the helper restores/relaunches the previous executable.
8. Confirm a source checkout can report the release but never enables binary
   installation.

## Packaging validation

The actual build is intentionally an operator step:

```bash
python -m utils.build_exe
test -x dist/CtrlSpeak
file dist/CtrlSpeak
```

When available:

```bash
desktop-file-validate /tmp/ctrlspeak.desktop
appstreamcli validate --no-net packaging/linux/io.trueai.ctrlspeak.metainfo.xml
```

Also inspect the bundle's startup log at
`$XDG_CONFIG_HOME/CtrlSpeak/logs/ctrlspeak.log` (or
`~/.config/CtrlSpeak/logs/ctrlspeak.log`) for missing shared libraries/backends.

## Legacy workstation automation

`python main.py --automation-flow` remains the v0.3 provisioned Windows
workstation harness. Its SendInput and bundled CUDA-wheel stages are not a Linux
acceptance test. Do not use its host-level guidance on an Ubuntu system.

## Companion API tests

The maintained role-aware service is in `server/whisper_transcription`. Its
headless suite uses a fake model and does not download CUDA/model assets, bind a
network port, restart systemd, or change a firewall:

```bash
cd server/whisper_transcription
python ../../scripts/run_bounded_tests.py --timeout 180 --cwd . -q
python -m compileall app tests
```

The server tests cover the OpenAPI version/field, authentication boundary,
legacy single-language compatibility, ordered allowlist propagation, invalid
policy rejection, hard refusal of out-of-policy responses, corrections,
confirmed-text feedback, and explicit CPU runtime selection. The suite and
editable package metadata are checked on Python 3.11 and 3.12. A deployment
acceptance test must additionally use real audio against its explicitly
configured CUDA or CPU service and assert the response language occurs in the
requested allowlist.

The v0.7 server suite also verifies safe provider-health capability fields,
per-attempt and total-route durations, worker inference duration, fallback
error timing, and exclusion of credential content. Deployment acceptance must
compare those fields with observed provider order and must not infer or relabel
missing measurements.

## Production gateway and worker acceptance

Check the [signed fleet workflow](UPDATING.md#maintainer-release-workflow)
receipt and verify production independently:

1. Confirm the gateway, Ubuntu worker and external Nova STT helper report the
   candidate version and run the signed revision. Verify gateway/worker roles
   and protocol compatibility. Nova must not gain a CtrlSpeak listener.
2. Confirm the gateway retains all correction/audit rows, uses the existing
   authenticated identities, stores no OpenAI key, and listens only on its
   intended private WireGuard address.
3. Confirm capabilities publish the telemetry feature flags and bounded worker
   health values without secrets or transcript content.
4. Send real restricted-English audio through the gateway to the Ubuntu GPU.
   Assert non-empty corrected text, the requested language policy, the actual
   GPU provider, non-negative attempt/routing/inference timings, and no
   degradation.
5. Verify OpenAI/Tiny fallback routes and GPU S1 canaries. Exercise the
   worker-offline circuit in a controlled test; don't take a healthy production
   worker down just to prove the timeout.
6. Verify the isolated helper's codec self-test and live gateway canary.
   Confirm Nova Hermes stays active without modifying its configuration or
   restarting its process.
