"""Exercise the actual Aurora window and dock on an isolated Windows CI desktop."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def verify():
    from PySide6.QtCore import QEventLoop, QMetaObject, QPointF, QTimer, Qt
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
        # PySide's QTest.qWait can retain the GIL for the whole tick. In a
        # polling loop that starves the worker between every Win32/SQLite
        # call, unlike the shipping Qt event loop. Dispatch real Qt events
        # (including incoming UIA requests) and let the worker run freely.
        pump = QEventLoop()
        QTimer.singleShot(30, pump.quit)
        pump.exec()

    def click(root, name):
        item = root.findChild(QQuickItem, name)
        assert item and item.isVisible() and item.isEnabled(), name
        if name == "runAssistantText":
            # Invoking the signal on an inactive window skips the activation
            # normally caused by the user's click. Drive the actual Run button.
            from PySide6.QtCore import QPointF
            import ctypes
            from ctypes import wintypes as w
            win_id = int(window.winId())
            current = command_desktop.foreground()
            print("Before Run, control centre foreground", bool(current and current.hwnd == win_id),
                  current.app if current else "none", flush=True)
            centre = item.mapToScene(QPointF(item.width()/2, item.height()/2)).toPoint()
            origin = w.POINT(0, 0)
            user = ctypes.windll.user32
            assert user.ClientToScreen(w.HWND(win_id), ctypes.byref(origin))
            x = origin.x + round(centre.x() * window.devicePixelRatio())
            y = origin.y + round(centre.y() * window.devicePixelRatio())
            target = command_desktop.Target(win_id, os.getpid(), win_id, "CtrlSpeak")
            win.protect(target)
            assert win.visible(target, (x, y)), "Run is covered"
            assert user.SetCursorPos(x, y)
            QTest.qWait(150)
            assert win.visible(target, (x, y)) and win.cursor() == (x, y)
            assert win._input((2, 0, 0), (4, 0, 0)) == 2
            QTest.qWait(90)
            assert not window.findChild(QQuickItem, "assistantText").property("text"), "Run did not submit"
        else:
            assert QMetaObject.invokeMethod(item, "click"), name
        refresh()

    def done():
        started = time.monotonic()
        end = started + 18
        while commands.busy() and time.monotonic() < end:
            refresh()
        refresh()
        print("Aurora desktop request", commands.phase, commands.message,
              f"({time.monotonic() - started:.2f}s)", flush=True)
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
            if hasattr(commands, "set_task_provider"):
                commands.set_task_provider("gemini")
            commands.set_decision("AIza" + "x"*35, 1, False)
            QTest.qWait(350)
            refresh()
            if commands.assistant.tasks:
                # Zero-click auto-arm may already have enabled tasks when saved credentials exist.
                click(window, "desktopTasks")
                assert not commands.assistant.tasks
            click(window, "desktopTasks")
            assert commands.assistant.tasks
            field = window.findChild(QQuickItem, "assistantText")
            for option in ("Quick", "Precise", "Balanced"):
                click(window, "pace" + option)
                assert app.bridge.state["taskPace"] == option.lower()
            print("Aurora switched all three task paces before a real UIA navigation", flush=True)
            field.setProperty("text", "Task go to the Guide tab")
            turns = []
            guide_start = time.monotonic()

            def planner(key, body):
                context = json.loads(json.loads(body)["contents"][0]["parts"][0]["text"])
                rows = context["current_screen"]["controls"]
                guide = next(r for r in rows if r["label"] == "Guide" and r["role"] == "tabitem")
                print("Guide observation", len(turns) + 1, f"+{time.monotonic() - guide_start:.2f}s",
                      "selected:", guide.get("selected_or_on"), flush=True)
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

            with patch("utils.task_gemini._post_generate",
                       lambda key, model, body, **kw: planner(key, body)), patch.object(
                    command_desktop, "foreground", packaged):
                click(window, "runAssistantText")
                done()
            assert window.property("currentPage") == "Guide" and len(turns) == 2, turns
            assert commands.task_detail == "Guide", commands.message
            print("Aurora autonomous task switch, Run and verified Guide navigation passed", flush=True)

            window.setProperty("currentPage", "Commands")
            QTest.qWait(180)
            # Same real UIA target, different contract. A guide must never
            # navigate. Only the simulated user's Qt click should change pages.
            hints = []

            def coach(key, body):
                context = json.loads(json.loads(body)["contents"][0]["parts"][0]["text"])
                assert context["guide"]["mode"] == "show_only"
                row = next(r for r in context["current_screen"]["controls"]
                           if r["label"] == "Guide" and r["role"] == "tabitem")
                if context["guide"]["next_step"] > 1:
                    assert context["guide"]["user_clicked_highlight"]
                    assert row.get("selected_or_on") is not False
                    action = 'done "Guide"'
                else:
                    action = 'step 1 #' + str(row["id"]) + ' "Select Guide"'
                hints.append(action)
                print("Guide hint observation", len(hints), flush=True)
                payload = json.dumps(dict(action=action, expect="Guide", review=False))
                return {"usageMetadata": {"promptTokenCount": 128, "totalTokenCount": 156},
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": payload}]}}]}

            def visible_items(parent):
                if parent.isVisible():
                    yield parent
                    for child in parent.childItems():
                        yield from visible_items(child)

            field = window.findChild(QQuickItem, "assistantText")
            field.setProperty("text", "Guide me through opening the Guide tab")
            with patch("utils.task_gemini._post_generate",
                       lambda key, model, body, **kw: coach(key, body)), patch.object(
                    command_desktop, "foreground", packaged):
                click(window, "runAssistantText")
                done()
                assert window.property("currentPage") == "Commands" and len(hints) == 1
                assert commands.guide and commands.annotations, commands.message
                assert commands._anchors and panel.annotations
                # A real Win32 resize should dismiss a stale pointer without
                # submitting a new request. Refresh only on explicit Check.
                original_size = window.size()
                window.resize(original_size.width() - 55, original_size.height() - 22)
                QTest.qWait(350)
                refresh()
                assert window.size() != original_size and not commands.annotations and len(hints) == 1
                assert commands.guide and "Check screen" in commands.guide.notice
                window.resize(original_size)
                QTest.qWait(200)
                click(panel.dock.rootObject(), "dockGuideCheckButton")
                done()
                assert len(hints) == 2 and commands.annotations and commands.guide.cursor == 0
                QTest.qWait(340)
                refresh()
                assert commands.annotations, "A stationary target must stay visible under the overlay"
                print("Aurora dropped stale marks after a native resize and refreshed only on Check", flush=True)
                x, y, width, height = commands.annotations[0]["rect"]
                nav = next(item for item in visible_items(window.contentItem())
                           if item.property("text") == "Guide" and hasattr(item, "clicked"))
                pos = nav.mapToScene(QPointF(nav.width()/2, nav.height()/2)).toPoint()
                commands.guide_interaction((x + width//2, y + height//2))
                QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
                QTest.qWait(180)
                refresh()
                assert window.property("currentPage") == "Guide" and len(hints) == 2
                assert not commands.annotations and commands.guide.touched
                click(panel.dock.rootObject(), "dockGuideNextButton")
                done()
                assert commands.guide.complete and len(hints) == 3, commands.message
                click(panel.dock.rootObject(), "dockGuideEndButton")
                assert not commands.guide and not commands.annotations
            print("Aurora guide waited for user input and verified fresh UIA state on Next", flush=True)

            window.setProperty("currentPage", "Commands")
            QTest.qWait(180)
            # Give Ask only an action from the same simulated engine that
            # successfully navigated earlier. No dispatch or retry is allowed.
            click(window, "askOnlyButton")
            assert commands.ask_only
            seen = []

            def bad_reply(key, body):
                context = json.loads(json.loads(body)["contents"][0]["parts"][0]["text"])
                assert context["interaction"] == "ask_only"
                seen.append(True)
                target = next(r for r in context["current_screen"]["controls"]
                              if r["label"] == "Guide" and r["role"] == "tabitem")
                payload = json.dumps(dict(action="click #" + str(target["id"]), expect="Guide", review=False))
                return {"usageMetadata": {"promptTokenCount": 128, "totalTokenCount": 156},
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": payload}]}}]}

            field = window.findChild(QQuickItem, "assistantText")
            field.setProperty("text", "What does the Guide tab do?")
            with patch("utils.task_gemini._post_generate",
                       lambda key, model, body, **kw: bad_reply(key, body)), patch.object(
                    command_desktop, "foreground", packaged):
                click(window, "runAssistantText")
                done()
            assert seen == [True] and "Ask only" in commands.ask_notice, commands.message
            assert window.property("currentPage") == "Commands"
            field.setProperty("text", "do not replay this draft")
            click(panel.dock.rootObject(), "dockAskOnlyButton")
            assert not commands.ask_only and not field.property("text")
            print("Aurora Ask only blocked a real UIA tab target and cleared both drafts on exit", flush=True)
            # A planner can request a single review even for an ordinary
            # tab. Drive the actual transient card, including the press ticket.
            turns.clear()
            def reviewed_planner(key, body):
                result = planner(key, body)
                part = result["candidates"][0]["content"]["parts"][0]
                reply = json.loads(part["text"])
                reply["review"] = len(turns) == 1
                part["text"] = json.dumps(reply)
                return result

            field.setProperty("text", "Task go to the Guide tab")
            with patch("utils.task_gemini._post_generate",
                       lambda key, model, body, **kw: reviewed_planner(key, body)), patch.object(
                    command_desktop, "foreground", packaged):
                click(window, "runAssistantText")
                end = time.monotonic() + 8
                while commands.busy() and commands.phase != "review" and time.monotonic() < end:
                    refresh()
                refresh()
                assert commands.phase == "review" and panel.panel.isVisible(), commands.message
                assert window.property("currentPage") == "Commands" and len(turns) == 1
                ticket = commands.serial
                assert not commands.approve(ticket - 1)
                item = panel.panel.rootObject().findChild(QQuickItem, "approveStepButton")
                assert item and item.isEnabled() and item.isVisible()
                pos = item.mapToScene(QPointF(item.width()/2, item.height()/2)).toPoint()
                QTest.mouseClick(panel.panel, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
                refresh()
                assert not commands.approve(ticket)
                done()
            assert window.property("currentPage") == "Guide" and len(turns) == 2, turns
            assert commands.task_detail == "Guide" and not panel.panel.isVisible(), commands.message
            print("Aurora Allow once rejected a stale ticket and dispatched one reviewed tab change", flush=True)
            window.setProperty("currentPage", "Commands")
            QTest.qWait(180)
            from PySide6.QtGui import QGuiApplication
            page = window.findChild(QQuickItem, "commandsView")
            assert page and page.setProperty("section", 3)
            refresh()
            click(window, "copyAgentTiming")
            report = json.loads(QGuiApplication.clipboard().text())
            assert report["reviews"] == 1 and report["turns"] == 2 and report["observations"] >= 2, report
            assert report["engine"] in ("gemini", "gemini_free") and report["actions"] == ["click"], report
            assert report["result"] == "done" and report["evidence"] == "screen", report
            assert "Guide" not in str(report) and commands.history
            click(window, "clearAgentActivity")
            assert not commands.snapshot()["lastRun"] and not commands.task_report() and not commands.history
            print("Activity exported only reviewed click timings and cleared local history", flush=True)
            page.setProperty("section", 0)
            refresh()
            click(window, "voiceFollowupSwitch")
            assert app.bridge.state["assistantVoiceFollowups"] and not commands.assistant.live
            commands.clear_conversation()
            commands.record_conversation(goal="Compare storage", kind="reply", reply="The archive is larger.")
            commands.record_conversation(goal="Explain this", kind="question", reply="Which file?")
            refresh()
            dock = panel.dock.rootObject()
            assert dock.property("replyPrimary") == "Which file?"
            before = commands.conversation_context()
            click(dock, "dockEarlierReply")
            assert dock.property("replyPrimary") == "The archive is larger."
            assert not dock.findChild(QQuickItem, "dockReadReplyButton").isVisible()
            click(dock, "dockCopyReplyButton")
            assert QGuiApplication.clipboard().text() == "The archive is larger."
            click(dock, "dockLatestReply")
            assert dock.property("replyPrimary") == "Which file?" and commands.conversation_context() == before
            assert not commands.busy() and "The archive is larger." not in str(commands.snapshot())
            print("Aurora earlier reply navigation and Copy preserved the pending question", flush=True)
            entered = threading.Event()

            def silence(_path, stop, endpoint):
                entered.set()
                assert stop.wait(4)

            with patch.object(system, "record_audio", silence), patch(
                    "utils.voice_commands.recognize", side_effect=AssertionError("Unexpected transcription")) as speech:
                click(panel.dock.rootObject(), "listenAssistant")
                assert entered.wait(2)
                refresh()
                assert panel.dock.rootObject().property("hasResultBanner")
                # Simulate the low-level hook before Qt gets the physical button press.
                x, y, w, h = commands.dock_rect
                owner._click(x + w // 2, y + h // 2, SimpleNamespace(name="left"), True)
                click(panel.dock.rootObject(), "dockTypeOverrideButton")
                commands.worker.join(2)
                assert not commands.busy() and not commands.assistant.live
                assert commands.conversation_card()["reply"] == "Which file?"
                assert panel.dock.rootObject().property("inputActive")
                speech.assert_not_called()
            assert not panel.dock.flags() & Qt.WindowDoesNotAcceptFocus
            print("Aurora Listen to Type handoff kept the question and dropped microphone audio", flush=True)

            # A real switch and a disposable settings file. Never open a microphone.
            from utils import config_paths
            window.setProperty("currentPage", "Key Phrases")
            QTest.qWait(220)
            with patch.object(system, "sync_passive_listener_from_settings") as sync:
                toggle = window.findChild(QQuickItem, "keyPhrasesPlaybackSwitch")
                assert toggle and toggle.isVisible() and toggle.isEnabled() and not toggle.property("checked")
                for expected in (True, False):
                    click(window, "keyPhrasesPlaybackSwitch")
                    assert toggle.property("checked") is expected, app.bridge.state["keyPhrasesError"]
                    assert config_paths.load_settings()["key_phrases_pause_playback"] is expected
                assert sync.call_count >= 2
            print("Aurora playback pause switch saved and restored both states", flush=True)

            from utils.playback_guard import windows_peak
            probes = []
            def check_meter():
                try:
                    with windows_peak() as peak:
                        level = peak()
                        assert 0 <= level <= 1
                        probes.append("default output level available")
                except OSError as exc:
                    assert str(exc) == "Windows audio meter unavailable"
                    probes.append("no usable render endpoint on runner")
            probe_thread = threading.Thread(target=check_meter, daemon=True)
            probe_thread.start()
            probe_thread.join(4)
            assert probes
            print("Windows playback meter probe", probes[0], flush=True)
    finally:
        commands.configure(False, False, False, commands.key)
        panel.dispose()
        app.dispose()
        system._dictation_controller = None


if __name__ == "__main__":
    if sys.platform != "win32" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Use an isolated Windows CI runner.")
    # Record Python stack locations if a blocked native call stalls this UI
    # test. Leave the job deadline unchanged and omit all frame locals.
    import faulthandler
    faulthandler.dump_traceback_later(35, repeat=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.environ.update(APPDATA=folder, LOCALAPPDATA=folder, CTRLSPEAK_BACKEND="api",
                          CTRLSPEAK_API_URL="http://127.0.0.1:9")
        with patch("utils.credential_store.load_openai_api_key", lambda: None), patch(
                "utils.credential_store.gemini_free_confirmed", lambda key: key == "AIza" + "x"*35):
            verify()
