"""Exercise the tray startup and Win32 resume path without sleeping the PC.

Native keyboard/mouse hooks are installed, but all physical input is filtered
out before CtrlSpeak receives it. No microphone, network, insertion or tray
icon is used. Only our process's own hidden HWND gets the test messages.
"""
import ctypes
from ctypes import wintypes
from contextlib import ExitStack
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def exercise():
    import main as app
    import pystray
    from pynput import keyboard, mouse
    from utils import gui, system, dictation_integration as di, transcription_backend as backend

    key_hooks = []
    real_key, real_mouse = keyboard.Listener, mouse.Listener
    def keyboard_factory(**opts):
        # Returning False ignores the event for this observer; suppress remains False.
        opts["win32_event_filter"] = lambda *_: False
        hook = real_key(**opts)
        key_hooks.append((hook, opts["on_press"], opts["on_release"]))
        return hook

    def mouse_factory(**opts):
        opts["win32_event_filter"] = lambda *_: False
        return real_mouse(**opts)

    icon_stop = threading.Event()
    class QuietIcon:
        def __init__(self, *_args, **_kwargs): pass
        def run(self): icon_stop.wait(20)
        def stop(self): icon_stop.set()
        def update_menu(self): pass

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Offline resume test reached an external operation")

    send = ctypes.WinDLL("user32").SendMessageW
    send.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    send.restype = ctypes.c_ssize_t
    errors = []
    phase = 0
    before_mouse = session = controller = None
    deadline = time.monotonic() + 15
    def check():
        nonlocal phase, before_mouse, controller, session
        try:
            assert time.monotonic() < deadline, (
                f"Timed out in wake test phase {phase}: hooks={len(key_hooks)}, "
                f"previous_alive={key_hooks[0][0].is_alive() if key_hooks else None}, "
                f"mouse_ready={controller.mouse_ready if controller else None}, "
                f"keyboard_fault={controller.keyboard_fault if controller else None}"
            )
            if phase == 0 and key_hooks and key_hooks[0][0].running:
                controller = system._dictation_controller
                before_mouse = controller.mouse
                system.settings["dictation_live_enabled"] = True
                assert system.start_dictation_mode("live")
                session = controller.session
                key_hooks[0][1](keyboard.Key.ctrl_r)  # No release before sleep.
                assert controller.gestures.keys_down
                hwnd = gui._windows_power_monitor.hwnd
                assert hwnd
                for event in (4, 18, 7):
                    send(hwnd, 0x218, event, 0)
                phase = 1
            elif (phase == 1 and len(key_hooks) == 2 and system.listener is key_hooks[1][0]
                  and controller.mouse_ready and not controller.resume_requested.is_set()):
                assert controller is system._dictation_controller and controller.session is session
                assert not key_hooks[0][0].is_alive() and not before_mouse.is_alive()
                assert session.muted and not controller.gestures.keys_down
                key_hooks[0][2](keyboard.Key.ctrl_r)  # Late stale callback must not finish.
                assert not session.finishing
                key_hooks[1][1](keyboard.Key.ctrl_r)
                key_hooks[1][2](keyboard.Key.ctrl_r)
                phase = 2
            elif phase == 2 and session.done.is_set():
                assert session.finishing and not session.cancel.is_set()
                assert len(key_hooks) == 2
                gui.application.quit()
                return
            gui.scheduler.after(40, check)
        except Exception as exc:
            errors.append(exc)
            gui.application.quit()

    ensure = gui.ensure_management_ui_thread
    def prepare_qt_application():
        ensure()
        gui.scheduler.after(80, check)

    with ExitStack() as stack:
        for obj, attr, replacement in (
            (app, "ensure_management_ui_thread", prepare_qt_application), (app, "show_splash_screen", lambda *_: None),
            (backend, "initialize_openai_api_key_from_secure_storage", lambda: False),
            (pystray, "Icon", QuietIcon), (keyboard, "Listener", keyboard_factory), (mouse, "Listener", mouse_factory),
            (system, "play_ui_cue", lambda *_: None), (system, "_show_recording_overlay", lambda: None),
            (system, "notify", lambda *_a, **_k: None), (di, "desktop_target", lambda: "isolated-test"),
            (di.DesktopDictationController, "_capture", lambda self, stop, *_: stop.wait(18)),
            (di.DesktopDictationController, "_transcribe", forbidden), (di.DesktopDictationController, "_deliver", forbidden),
            (system, "on_press", forbidden),
        ):
            stack.enter_context(patch.object(obj, attr, replacement))
        try:
            assert app.main(["ctrlspeak"]) == 0
            if errors:
                raise errors[0]
            assert phase == 2 and session.done.is_set()
        finally:
            system.stop_client_listener()
            system.release_single_instance_lock()
            logging.shutdown()
    print("Windows tray startup: native wake pair, hook replacement, stale release ignored, Live finished with fresh Right Ctrl.")


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("Requires Windows")
    with tempfile.TemporaryDirectory(prefix="ctrlspeak-wake-") as profile:
        os.environ.update(APPDATA=profile, CTRLSPEAK_BACKEND="api", CTRLSPEAK_API_URL="http://127.0.0.1:1")
        exercise()
