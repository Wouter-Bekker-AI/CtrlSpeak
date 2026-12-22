"""Exercise the actual Aurora window and dock on an isolated Windows CI desktop."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def verify():
    from PySide6.QtCore import QMetaObject, Qt
    from PySide6.QtQuick import QQuickItem
    from PySide6.QtTest import QTest
    from utils import command_desktop, config_paths, qt_gui as gui, qt_bridge, screen_windows as win, system
    from utils.dictation_integration import DesktopDictationController
    from utils.command_panel import CommandPanel
    config_paths.load_settings()
    gui.ensure_management_ui_thread()
    gui._queue_timer.stop()
    init = qt_bridge.AuroraBridge.__init__

    def offline_devices(self, *args, **kwargs):
        init(self, *args, **dict(kwargs, start_timer=False))

    with patch.object(qt_bridge.AuroraBridge, "__init__", offline_devices):
        app = gui.ManagementWindow()
    owner = system._dictation_controller = DesktopDictationController(system)
    owner.mouse_ready = True
    owner.mouse = SimpleNamespace(is_alive=lambda: True)
    commands = system.commands
    panel = CommandPanel(commands)
    window = app.window
    app.bring_to_front()
    window.setProperty("currentPage", "Commands")
    QTest.qWait(350)

    def refresh():
        commands.poll()
        app.bridge.poll()
        panel.refresh()
        QTest.qWait(30)

    def click(root, name):
        item = root.findChild(QQuickItem, name)
        assert item and item.isVisible() and item.isEnabled(), name
        assert QMetaObject.invokeMethod(item, "click"), name
        refresh()

    def done():
        end = time.monotonic() + 18
        while commands.busy() and time.monotonic() < end:
            refresh()
        refresh()
        print("Aurora desktop request", commands.phase, commands.message, flush=True)
        assert commands.phase == "result", commands.phase

    def microphone(path, stop, endpoint):
        # Real voice endpoint, simulated PCM and speech decoder.
        assert endpoint(b"\x00\x22" * (system.RATE//4)) is None
        phrase = endpoint(b"\x00\x00" * system.RATE)
        assert phrase
        Path(path).write_bytes(phrase)

    try:
        click(window, "startAssistant")
        assert commands.assistant.enabled and not commands.assistant.live and panel.dock.isVisible()
        # GitHub's elevated process token is confined to this disposable fixture.
        with patch.object(win, "_ordinary_process", lambda pid: pid == os.getpid()):
            field = window.findChild(QQuickItem, "assistantText")
            field.setProperty("text", "Please minimize the Control Speak window.")
            click(window, "runAssistantText")
            done()
            assert window.windowState() == Qt.WindowMinimized and commands.history[0]["route"].startswith("Typed")
            with patch.object(system, "record_audio", microphone), patch(
                    "utils.voice_commands.recognize", return_value=("Restore it", "Synthetic")):
                click(panel.dock.rootObject(), "listenAssistant")
                done()
            assert window.windowState() != Qt.WindowMinimized
            assert commands.history[0]["route"].startswith("Synthetic")
            assert commands.assistant.live and commands.heard == "Restore it"
            commands.cancel()
            app.bring_to_front()
            QTest.qWait(350)
            refresh()
            field.setProperty("text", "Click the Routing tab")
            click(window, "runAssistantText")
            done()
            assert window.property("currentPage") == "Routing"
            print("Aurora Start assistant, typed Run, Listen, voice endpoint, restore and navigation passed", flush=True)

            window.setProperty("currentPage", "Commands")
            commands.set_decision("AIza" + "x"*35, 1, False)
            QTest.qWait(350)
            refresh()
            click(window, "desktopTasks")
            assert commands.assistant.tasks
            field = window.findChild(QQuickItem, "assistantText")
            field.setProperty("text", "Task go to the Guide tab")
            turns = []

            def planner(key, body):
                context = json.loads(json.loads(body)["contents"][0]["parts"][0]["text"])
                rows = context["current_screen"]["controls"]
                print("Guide controls", [(r["role"], r["label"]) for r in rows if "Guide" in r["label"]], flush=True)
                guide = next(r for r in rows if r["label"] == "Guide")
                line = 'done "Guide"' if turns else 'click #' + str(guide["id"])
                turns.append(line)
                data = json.dumps(dict(action=line, expect="Guide", review=False))
                return {"usageMetadata": {"promptTokenCount": 128, "totalTokenCount": 156},
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": data}]}}]}

            # This source test runs as python.exe. Give only the local fixture
            # the app name seen by UI Automation in a packaged installation.
            original = command_desktop.foreground
            def packaged():
                from dataclasses import replace
                target = original()
                return replace(target, app="CtrlSpeak") if target and target.pid == os.getpid() else target

            with patch("utils.screen_vision._generate", planner), patch.object(
                    command_desktop, "foreground", packaged):
                click(window, "runAssistantText")
                done()
            assert window.property("currentPage") == "Guide" and len(turns) == 2, turns
            assert commands.task_detail == "Guide", commands.message
            print("Aurora autonomous task switch, Run and verified Guide navigation passed", flush=True)
    finally:
        commands.configure(False, False, False, commands.key)
        panel.dispose()
        app.dispose()
        system._dictation_controller = None


if __name__ == "__main__":
    if sys.platform != "win32" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Use an isolated Windows CI runner.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.environ.update(APPDATA=folder, LOCALAPPDATA=folder, CTRLSPEAK_BACKEND="api",
                          CTRLSPEAK_API_URL="http://127.0.0.1:9")
        verify()
