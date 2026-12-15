# CtrlSpeak Ground Rules (Authoritative Reference)

## Scope and immutability
- This document captures the non-negotiable architectural, operational, and process rules for CtrlSpeak. Treat it as binding policy—future changes to these requirements must be explicitly approved by maintainers, and implementations must continue to honor every rule recorded here.
- The ground rules themselves cannot be relaxed or ignored. When you extend the project, redesign within these boundaries rather than weakening them.

## Mandatory orientation for AI agents
- On your first pass through this repository, read **every** Markdown file so you understand the existing expectations before editing code. That includes `README.md`, everything under `docs/` (especially [the testing playbook](TESTING.md)), and any test-specific notes.
- When you make code changes that affect or invalidate existing documentation, update the impacted Markdown files in the same change set so the written guidance never diverges from reality.

## Repository mutability lifecycle
- During development (source checkout inside Git), the repository can be freely read and written so contributors and AI agents can iterate. Use version control to manage those edits.
- Once CtrlSpeak is packaged into an executable, treat the installed directory as **read-only during ordinary runtime**. Assets resolve relative to the application base via `get_app_base_dir`, so recording, models, settings, logs, caches, and other runtime features must never create or modify files beside the executable bundle. The only approved exception is an explicit, signed update transaction: after user confirmation and full manifest/size/hash verification, the detached updater may create a verified sibling candidate and atomically replace the stable installed executable. It must retain a verified rollback copy in the AppData/XDG transaction directory and may not use this exception for general persistence.【F:utils/config_paths.py†L106-L120】

## Runtime storage boundaries
- All persistent runtime data lives under the CtrlSpeak application data directory: `%APPDATA%\CtrlSpeak` on Windows or the platform-equivalent configuration root elsewhere. `get_config_dir` creates the required subdirectories (`models/`, `cuda/`, `temp/`, and `logs/`) ahead of time—place every generated file under this tree.【F:utils/config_paths.py†L33-L68】
- User settings are stored exclusively in the platform config directory (`%APPDATA%\CtrlSpeak\settings.json` on Windows or `$XDG_CONFIG_HOME/CtrlSpeak/settings.json` on Linux). Defaults guarantee CPU transcription with the `small` Whisper checkpoint until the user opts into different hardware or model sizes.【F:utils/config_paths.py†L19-L103】

## Logging requirements
- Every module must obtain loggers through `utils.config_paths.get_logger`. This seeds a rotating file handler under the platform CtrlSpeak config directory and wires global logging so warnings and exceptions are persisted. Never replace the logger wiring or redirect logs elsewhere.【F:utils/config_paths.py†L127-L163】
- When errors occur (I/O, GUI, CUDA, networking, etc.), catch the exception and log via the project logger so the failure is captured in AppData. Existing code uses `logger.exception(...)` as the pattern—follow it for new code paths.【F:utils/config_paths.py†L73-L81】【F:utils/system.py†L781-L788】【F:utils/models.py†L62-L83】

## Desktop UI ownership and threading
- The approved 0.9.0 Aurora Glass migration replaces the Tk management interface with **PySide6 and Qt Quick**. One `QApplication` owns the desktop UI and its QML views on the **main thread**. Modal setup/confirmation dialogs share that Qt owner. Do not create a competing toolkit event loop, put GUI ownership on a worker thread or retain a Tk management-window fallback.
- Background threads may request UI work only through queued signals or the management dispatcher. Window creation, widget/property mutation and overlay updates run on the GUI owner thread. Preserve generation checks so late worker results cannot overwrite current state.
- The existing isolated Tk/X11 clipboard adapter is a compatibility implementation for clipboard restoration, not another management UI. It must remain withdrawn, process only its owned clipboard transaction and clean up its resources. Replacing that adapter is separate work and must preserve the X11 insertion contract below.
- GUI initialization remains separate from maintenance, version and headless health commands. A missing graphical session must not prevent those commands from reporting their result.

## Mode selection and preference persistence
- `DEFAULT_SETTINGS` codifies first-run behavior: mode unset, device preference `cpu`, and Whisper model `small`. Keep these defaults intact to ensure safe startup on machines without GPU support.【F:utils/config_paths.py†L19-L28】
- `ensure_mode_selected` persists the user’s choice between **Client + Server** and **Client Only** modes, prompting only on first run. Client-only builds force the `client` mode once, while combined builds insist the local model download completes before proceeding. Do not bypass this workflow or write configuration elsewhere.【F:utils/gui.py†L712-L778】
- Device and model selections persist through `set_device_preference` and `set_current_model_name`, ensuring later launches remember CPU/GPU usage and the active Whisper checkpoint. Always update preferences through these setters so `settings.json` stays authoritative.【F:utils/models.py†L96-L146】
- GPU execution remains optional. `resolve_device` (via `cuda_runtime_ready`) automatically falls back to CPU when CUDA runtime files are missing or the user selected CPU. Never assume CUDA availability without consulting these helpers.【F:utils/models.py†L999-L1124】

## Model and CUDA assets
- Whisper weights are always staged under `%APPDATA%\CtrlSpeak\models`. The helpers `model_store_path_for` and `model_files_present` encode the layout—do not introduce alternate caches or download directories.【F:utils/models.py†L148-L181】
- CUDA support searches `%APPDATA%\CtrlSpeak\cuda\12.3` (plus bundled/wheel fallbacks) when staging DLLs, and `configure_cuda_paths` extends `PATH` accordingly. Keep GPU runtime files confined to this tree and never install them beside the executable.【F:utils/models.py†L340-L370】
- Model downloads and CUDA installers must emit human-readable traces under `%APPDATA%\CtrlSpeak\logs`, preserving visibility into staged work.【F:utils/models.py†L62-L83】【F:utils/models.py†L190-L200】

## Client/server responsibilities
- In **Client Only** mode the app records audio locally but relies on a LAN server discovered by the listener threads. Keep the hotkey listener and discovery refresh logic running so remote inference stays responsive; do not disable them in client mode.【F:utils/system.py†L685-L753】
- The embedded HTTP server handles `/transcribe` uploads by writing them to a temp file under AppData, performing local transcription, and deleting the temporary audio before responding. Preserve this contract when making server-side changes.【F:utils/system.py†L754-L789】

## Text injection strategy
- Text insertion follows a strict priority on Windows: SendInput for consoles, AnyDesk, and other remote-hosted windows; direct message-based insertion for standard local controls; clipboard or simulated typing as fallbacks. Preserve this order so remote desktops and terminals continue working.【F:utils/windows_input.py†L385-L439】
- Remote-control contexts rely on the Windows SendInput (“force auto input”) path. Do not revert to Win32 clipboard-only approaches for these windows because they break AnyDesk and console compatibility.【F:utils/windows_input.py†L413-L432】
- The preceding priority remains the Windows adapter contract. Linux routes lazily to a separate X11 adapter, so a Linux process must not import or initialize Win32 APIs.
- Linux global hooks, insertion, and active-field capture are supported only on X11. Native Wayland and headless sessions must fail with actionable guidance and leave the management path alive; they must never be presented as working.
- Linux clipboard operations prefer `xclip` and fall back to an included withdrawn tkinter/X11 owner when it is absent. Both paths restore prior text, avoid overwriting advertised non-text formats, and never synthesize Enter. The Tk owner must service selection events and clean up its root; direct typing is only a safe last resort for single-line ASCII.

## Temporary recordings and cleanup
- Microphone captures are staged in `%APPDATA%\CtrlSpeak\temp` via `create_recording_file_path`, and `cleanup_recording_file` removes them when finished. Always use these helpers so no recordings are left beside the executable.【F:utils/config_paths.py†L65-L81】【F:utils/system.py†L650-L752】

## Testing obligations before submitting changes
- Run the compile smoke test to ensure every module still compiles to bytecode: `python -m compileall .`.
- Execute the core headless pytest suite on every change: `python scripts/run_bounded_tests.py --timeout 180 -m core_headless`. The run must succeed; if it fails, stop, investigate, and explain the failure in your status update before proceeding. See [required checks](TESTING.md#required-headless-checks).
- Regularly run the [opt-in embedded integration](TESTING.md#opt-in-embedded-integration) and the combined suite to catch regressions that span the entire pipeline. Use an isolated profile and bounded runner.
- v0.4 Linux changes additionally require focused routing, XDG, packaging metadata, CUDA-loader, clipboard restoration, and observer-only Enter tests. Physical X11 microphone/tray/injection validation and the actual PyInstaller build remain release-host checks that headless tests cannot prove.
- v0.5 update changes additionally require manifest/signature, exact asset selection, resume/range, bounded download, coordinator generation, settings migration, helper replacement, health receipt, rollback, stable-filename packaging, and release-tool tests. Core tests use dummy files only and must never replace the running CtrlSpeak executable.

## Application update trust and lifecycle

- Standard CtrlSpeak trusts only the hard-coded `Wouter-Bekker-AI/CtrlSpeak` stable channel, product `ctrlspeak`, variant `standard`, and embedded Ed25519 public key. These are not user-editable settings.
- Never install from a tag alone, a loosely matched filename, an unsigned manifest, an invalid signature, an unexpected redirect, a wrong product/platform/architecture, or a size/hash mismatch.
- Network, download, hashing, and update discovery run off the GUI owner thread. UI changes return through queued dispatch and stale worker generations are ignored.
- Source checkouts are informational only. The GUI must never run Git or overwrite source with a packaged executable.
- The external helper must wait for the current process to exit, preserve a verified old executable, replace atomically, demand a matching new-process health receipt, and roll back on launch/health failure.
- Update journals, partials, backups, health markers, and updater logs live under the platform CtrlSpeak data directory. API tokens, transcripts, clipboard content, cookies, and signing secrets never enter updater logs.

## Documentation synchronization
- When code changes alter behavior, configuration, or user interaction, update the relevant Markdown documentation (`README.md`, files in `docs/`, etc.) in the same change set.
- This ground-rules document sets the guardrails those updates must respect; do not rewrite history to relax these requirements.

Adhering to this reference protects packaging constraints, logging visibility, client/server interoperability, UI stability, and operational readiness. Any change that conflicts with these principles must be redesigned until it complies.
