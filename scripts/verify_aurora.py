"""Verify the real Aurora Qt Quick pages without audio, hooks or network calls."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PAGES = ("Capture", "Guide", "Commands", "Key Phrases", "Transcription", "Routing", "Corrections", "Updates", "System")
SIZES = ((1280, 820), (1000, 720))


def _forbidden(*_args, **_kwargs):
    raise AssertionError("Aurora UI verification must not capture audio or connect to a host")


def _verify_startup(output: Path | None) -> dict:
    """Follow main -> run_tray -> the normal queued Open control centre action."""
    from utils import qt_gui as gui, qt_bridge, system, transcription_backend
    import main as entry

    stopped = threading.Event()
    observed = {"listener_requested": False, "tray_run": False, "window_opened": False}
    errors = []

    def inspect_window():
        try:
            owner = gui.management_window
            assert owner is not None and owner.window.isVisible()
            assert owner.window.property("currentPage") == "Capture"
            frame = owner.window.grabWindow()
            assert not frame.isNull(), "Normal startup did not render a frame"
            if output:
                assert frame.save(str(output / "startup-capture.png"))
            owner.close()
            assert not owner.window.isVisible()
            system.open_management_dialog(icon_holder[0], None)
            gui.scheduler.after(150, inspect_reopen)
            observed["window_opened"] = True
        except Exception as exc:
            errors.append(exc)
            gui.application.quit()

    def inspect_reopen():
        try:
            assert gui.management_window.window.isVisible(), "Tray callback did not reopen the same window"
            observed["tray_reopened"] = True
        except Exception as exc:
            errors.append(exc)
        finally:
            gui.application.quit()

    icon_holder = []

    class QuietIcon:
        def __init__(self, *_args, **_kwargs):
            icon_holder.append(self)

        def run(self):
            observed["tray_run"] = True
            system.open_management_dialog(self, None)
            system.enqueue_management_task(lambda: gui.scheduler.after(250, inspect_window))
            stopped.wait(25)

        def stop(self):
            stopped.set()

        def update_menu(self):
            pass

    real_bridge_init = qt_bridge.AuroraBridge.__init__

    def offline_bridge(self, *args, **kwargs):
        kwargs["offline"] = True
        return real_bridge_init(self, *args, **kwargs)

    def quiet_listener():
        observed["listener_requested"] = True

    with ExitStack() as scope:
        scope.enter_context(patch.dict(os.environ, {
            "CTRLSPEAK_BACKEND": "api", "CTRLSPEAK_API_URL": "http://127.0.0.1:1",
            "PYSTRAY_BACKEND": "dummy",
        }))
        import pystray
        scope.enter_context(patch.object(pystray, "Icon", QuietIcon))
        scope.enter_context(patch.object(qt_bridge.AuroraBridge, "__init__", offline_bridge))
        scope.enter_context(patch.object(transcription_backend, "initialize_openai_api_key_from_secure_storage", lambda: False))
        scope.enter_context(patch.object(system, "start_client_listener", quiet_listener))
        scope.enter_context(patch.object(system, "record_audio", _forbidden))
        scope.enter_context(patch.object(system, "on_press", _forbidden))
        scope.enter_context(patch.object(system, "play_ui_cue", lambda *_args, **_kwargs: None))
        try:
            assert entry.main(["ctrlspeak"]) == 0, "Normal application startup failed"
            if errors:
                raise errors[0]
            assert all(observed.values()) and observed.get("tray_reopened"), observed
        finally:
            stopped.set()
            system.shutdown_all()
            system.release_single_instance_lock()
    return {"ok": True, "entry": "main.main -> system.run_tray -> Open control centre", **observed,
            "scope": "Real startup and Qt rendering; native tray shell and microphone/hook adapters isolated"}


def verify_workflow_editor(owner, profile):
    """Exercise real QML delegates, including destruction during a confirmed delete."""
    from PySide6.QtCore import QObject, QPointF, Qt
    from PySide6.QtTest import QTest
    from utils.command_workflows import Workflows

    window, bridge = owner.window, owner.bridge
    commands = window.findChild(QObject, "commandsView")
    library = Workflows(Path(profile) / "fixture.sqlite3")

    def items(parent):
        if parent.isVisible():
            yield parent
            for child in parent.childItems():
                yield from items(child)

    def click(label):
        item = next((item for item in items(window.contentItem())
                     if item.property("text") == label and hasattr(item, "clicked")), None)
        assert item is not None and item.isEnabled(), label
        position = item.mapToScene(QPointF(item.width()/2, item.height()/2)).toPoint()
        assert 0 <= position.x() < window.width() and 0 <= position.y() < window.height(), (label, position)
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, position)
        QTest.qWait(100)

    # Permit only local workflow edits against a throwaway database. No polling
    # of the live system while presentation mode is temporarily lifted.
    bridge._timer.stop()
    try:
        with patch.object(bridge.system.commands, "workflows", library), patch.object(bridge, "_offline", False):
            bridge._publish(offlinePresentation=False)
            commands.setProperty("section", 1)
            QTest.qWait(140)
            click("Example")
            click("Save workflow")
            assert library.lookup("run reading mode") == ("next tab", "zoom in")
            click("Edit")
            click("2  Zoom in   ×")
            click("Save changes")
            assert library.lookup("run reading mode") == ("next tab",)
            click("Delete")
            click("Cancel")
            assert library.list()
            click("Delete")
            click("Confirm delete")
            assert not library.list()
            click("Example")
            click("Save workflow")
            click("Delete")
            assert library.list(), "A new workflow inherited an old confirmation"
            click("Cancel")
            print("Workflow create, edit, delete and re-create verified in an isolated profile")
    finally:
        bridge._publish(offlinePresentation=True, workflows=[], workflowStatus="")
        commands.setProperty("section", 0)
        bridge._timer.start()


def verify_local_accessibility():
    """Exercise the static Windows UIA program against our own disposable Qt controls."""
    import ctypes
    from concurrent.futures import ThreadPoolExecutor
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QTabWidget, QPushButton
    from utils.command_desktop import Target, probe, match_label, _PROBE
    # This fixture has no user data. Trace stages to a temporary file as
    # Windows may discard captured stderr on a subprocess timeout.
    trace = Path(os.environ["APPDATA"]) / "uia-stages.txt"
    def traced_probe(target, labels):
        script = _PROBE
        for marker in ("$ErrorActionPreference", "foreach ($assembly",
                       "$ae =", "$root =", "$focus =", "$node = $focus", "$output =",
                       "$items =", "$tabs =", "Import-Module", "[Console]::WriteLine"):
            script = script.replace(marker, f"[IO.File]::AppendAllText(($env:APPDATA + '\\\\uia-stages.txt'), "
                                    f"' {marker}')\n" + marker, 1)
        with patch("utils.command_desktop._PROBE", script):
            return probe(target, labels)

    tabs = QTabWidget()
    tabs.resize(420, 260)
    button = QPushButton("Sample Search")
    tabs.addTab(button, "One")
    tabs.addTab(QPushButton("Other"), "Two")
    try:
        tabs.show()
        tabs.activateWindow()
        button.setFocus()
        QTest.qWait(350)
        hwnd = int(tabs.winId())
        if ctypes.windll.user32.GetForegroundWindow() != hwnd:
            print("UIA fixture skipped because the test window has no foreground desktop")
            return
        target = Target(hwnd, os.getpid(), hwnd, "Fixture")
        with ThreadPoolExecutor(max_workers=1) as pool:
            for labels in (True, False):
                # The UI Automation provider lives on the GUI thread. Pump native
                # messages with the GIL released while the inspector waits.
                print("Windows accessibility fixture", "labels" if labels else "tabs", flush=True)
                task = pool.submit(traced_probe, target, labels)
                loop = QEventLoop()
                timer = QTimer(loop)
                timer.timeout.connect(lambda: loop.quit() if task.done() else None)
                timer.start(20)
                loop.exec()
                timer.stop()
                try:
                    state = task.result()
                except Exception as exc:
                    # Only expose diagnostics here, in the disposable test window.
                    cause = exc.__context__
                    diagnostic = (getattr(cause, "stderr", None) or b"").decode("utf-8", "replace")
                    if trace.exists():
                        print("Fixture milestones", trace.read_text(encoding="utf-8"))
                    print(type(cause).__name__, diagnostic[:1200], flush=True)
                    raise
                if labels:
                    assert match_label("Sample Search", state["labels"])[2] > 0
                else:
                    assert len(state["tabs"]) == 2 and state["selected"] in state["tabs"]
        print("Native command inspection verified on isolated Qt buttons and tabs")
    finally:
        tabs.close()
        tabs.deleteLater()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Save native page screenshots and a JSON receipt here")
    parser.add_argument("--keep-open", action="store_true", help="Keep the isolated, offline Capture window open after checks")
    parser.add_argument("--startup-check", action="store_true", help="Check the normal main/tray entry in an isolated process")
    parser.add_argument("--offscreen-layout-check", action="store_true", help="Verify exact large layouts independently of the desktop size")
    args = parser.parse_args()
    if args.offscreen_layout_check:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    output = args.output_dir.resolve() if args.output_dir else None
    if output:
        output.mkdir(parents=True, exist_ok=True)

    # Isolation must precede imports that configure logging or read settings.
    with tempfile.TemporaryDirectory(prefix="ctrlspeak-aurora-check-") as profile, ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {"APPDATA": profile, "XDG_CONFIG_HOME": profile}))
        # Windows cannot delete the temporary profile while FileHandler owns it.
        stack.callback(logging.shutdown)
        stack.enter_context(patch("socket.socket.connect", _forbidden))
        stack.enter_context(patch("socket.socket.connect_ex", _forbidden))
        stack.enter_context(patch("pyaudio.PyAudio", _forbidden))

        from PySide6.QtCore import Qt, qInstallMessageHandler, qVersion
        from PySide6.QtQuick import QQuickItem, QQuickWindow
        from PySide6.QtTest import QTest
        from utils.config_paths import load_settings
        from utils.qt_gui import ManagementWindow, ensure_management_ui_thread, get_application

        messages = []
        qml_errors = []

        def message_handler(kind, context, message):
            text = str(message)
            messages.append(text)
            if ".qml:" in text or any(part in text for part in (
                "ReferenceError", "TypeError", "SyntaxError", "Binding loop",
                "Unable to assign", "Cannot assign", "is not a type",
                "is not installed", "failed to load component", "Error loading",
                "Cannot open", "Cannot read property", "is not defined", "Required property",
            )):
                qml_errors.append(text)
            print(text, file=sys.stderr)

        previous = qInstallMessageHandler(message_handler)
        stack.callback(qInstallMessageHandler, previous)
        if args.startup_check:
            receipt = _verify_startup(output)
            assert not qml_errors, "Startup QML errors:\n" + "\n".join(qml_errors)
            if output:
                (output / "startup-verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt, sort_keys=True))
            return 0
        load_settings()
        ensure_management_ui_thread()
        app = get_application()
        owner = ManagementWindow(icon=None, offline=True)
        window = owner.window
        try:
            assert isinstance(window, QQuickWindow), "The normal management surface must be a Qt Quick window"
            assert owner.engine.rootObjects(), "The real QML application did not create a root"
            assert window.contentItem() is not None, "Qt Quick scene root is missing"
            owner.bring_to_front()
            assert QTest.qWaitForWindowExposed(window, 3000), "Native window was not exposed"
            QTest.qWait(180)
            screen = window.screen() or app.primaryScreen()
            available = screen.availableGeometry()
            margins = window.frameMargins()
            offscreen = app.platformName() == "offscreen"
            screen_receipt = {
                "name": screen.name(), "available_geometry": [available.x(), available.y(), available.width(), available.height()],
                "device_pixel_ratio": screen.devicePixelRatio(),
                "frame_margins": [margins.left(), margins.top(), margins.right(), margins.bottom()],
            }
            if offscreen:
                sizes = SIZES
            else:
                # Exercise real desktop windows within its actual usable area.
                # The independent offscreen pass below covers the larger layouts.
                limit_width = available.width() - margins.left() - margins.right() - 16
                limit_height = available.height() - margins.top() - margins.bottom() - 16
                assert limit_width >= window.minimumWidth() and limit_height >= window.minimumHeight(), screen_receipt
                sizes = tuple(dict.fromkeys((min(w, limit_width), min(h, limit_height)) for w, h in SIZES))
            screenshot_names = []
            actual_sizes = []
            for width, height in sizes:
                owner.bring_to_front()
                assert QTest.qWaitForWindowExposed(window, 3000), "Native window was not exposed"
                QTest.qWait(180)
                window.resize(width, height)
                if not offscreen:
                    window.setPosition(available.x() + margins.left() + 8, available.y() + margins.top() + 8)
                for page in PAGES:
                    assert window.setProperty("currentPage", page), "Main.qml must expose currentPage"
                    owner.bridge.refresh()
                    QTest.qWait(120)
                    assert window.isVisible(), f"{page} unexpectedly hid the window"
                    assert window.property("currentPage") == page, f"Navigation did not select {page}"
                    assert (window.width(), window.height()) == (width, height), (
                        f"Requested layout {width}x{height} was not applied: {window.width()}x{window.height()}"
                    )
                    if not offscreen:
                        assert available.contains(window.frameGeometry()), f"{page} frame exceeds available desktop: {window.frameGeometry()} vs {available}"
                    frame = window.grabWindow()
                    assert not frame.isNull(), f"{page} produced an empty native frame"
                    assert frame.width() > 0 and frame.height() > 0
                    if output:
                        name = f"{page.lower().replace(' ', '-')}-{width}x{height}.png"
                        assert frame.save(str(output / name)), f"Unable to save {name}"
                        screenshot_names.append(name)
                from PySide6.QtCore import QObject
                window.setProperty("currentPage", "Commands")
                QTest.qWait(90)
                commands = window.findChild(QObject, "commandsView")
                assert commands is not None
                for section, tab_name in enumerate(("workflows", "google", "activity"), start=1):
                    assert commands.setProperty("section", section)
                    QTest.qWait(95)
                    frame = window.grabWindow()
                    assert not frame.isNull()
                    if output:
                        name = f"commands-{tab_name}-{width}x{height}.png"
                        assert frame.save(str(output / name))
                        screenshot_names.append(name)
                assert commands.setProperty("section", 0)
                actual_sizes.append([window.width(), window.height()])

            from PySide6.QtCore import QObject
            from types import SimpleNamespace
            from utils.command_panel import CommandPanel
            window.setProperty("currentPage", "Commands")
            QTest.qWait(100)
            if offscreen:
                verify_workflow_editor(owner, profile)
            field = window.findChild(QObject, "practiceCommand")
            assert field is not None and field.setProperty("text", "Could you switch to the next tab?")
            QTest.qWait(80)
            assert owner.bridge.state["commandPreview"] == "Next tab"
            assert field.setProperty("text", "next tab then zoom in")
            assert owner.bridge.state["commandPreview"] == "Next tab → Zoom in"
            assert field.setProperty("text", "do not scroll down")
            assert owner.bridge.state["commandPreview"].startswith("No match")
            fixture = dict(number=42, phase="review", title="Next tab", message="Chrome · Local Whisper",
                           rect=None, visible=True, seconds=15)
            mock_commands = SimpleNamespace(
                snapshot=lambda: dict(fixture), approve=_forbidden, cancel=_forbidden,
                task_detail="", heard="",
            )
            dry = CommandPanel(mock_commands)
            try:
                dry.refresh()
                QTest.qWait(140)
                assert not dry.panel.grabWindow().isNull()
                assert dry.panel.flags() & Qt.WindowDoesNotAcceptFocus
                fixture.update(steps=["next tab", "zoom in", "scroll down"], title="1 of 3 · Next tab")
                dry.refresh()
                QTest.qWait(110)
                assert not dry.panel.grabWindow().isNull()
                if output:
                    assert dry.panel.grabWindow().save(str(output / "plan-review.png"))
                fixture.update(phase="verify", title="Check the result")
                dry.refresh()
                assert dry.panel.rootObject().property("checking")
                fixture.update(phase="result", steps=[], rect=[80, 80, 180, 40])
                dry.refresh()
                assert dry.outline.flags() & Qt.WindowTransparentForInput
                fixture.update(
                    assistant=True, key="f8", rect=None, visible=False, phase="idle", steps=[],
                    taskProvider="openai", taskModel="gpt-6.1-terra",
                    taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
                    openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=24,
                )
                dry.refresh()
                QTest.qWait(110)
                assert dry.dock.isVisible() and not dry.panel.isVisible()
                assert dry.dock.flags() & Qt.WindowDoesNotAcceptFocus
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-ready.png"))
                    screenshot_names.append("assistant-ready.png")
                dry.dock.rootObject().setProperty("pickerOpen", True)
                QTest.qWait(110)
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-picker.png"))
                    screenshot_names.append("assistant-picker.png")
                # Also verify v0.16.0 5-route quick switcher & fallback chip in Agent Bar.
                fixture.update(
                    agentRouteId="antigravity_sub", agentRouteLabel="Antigravity", agentModelLabel="Helium High",
                    agentRoutingMode="auto",
                    fallbackNotice="OpenAI Subscription rate-limited (42s) — switched to Antigravity.",
                    agentRoutes=[
                        {"id": "openai_sub", "shortLabel": "Codex", "enabled": True, "paid": False, "paidOptIn": False, "status": "rate_limited"},
                        {"id": "antigravity_sub", "shortLabel": "Antigravity", "enabled": True, "paid": False, "paidOptIn": False, "status": "ready"},
                        {"id": "gemini_free", "shortLabel": "Gemini Free", "enabled": True, "paid": False, "paidOptIn": False, "status": "ready"},
                        {"id": "gemini_paid", "shortLabel": "Gemini Paid", "enabled": False, "paid": True, "paidOptIn": False, "status": "disabled"},
                        {"id": "openai_paid", "shortLabel": "OpenAI Paid", "enabled": False, "paid": True, "paidOptIn": False, "status": "disabled"},
                    ],
                )
                dry.refresh()
                QTest.qWait(110)
                assert dry.dock.rootObject().findChild(QObject, "dockFallbackNoticeCard").property("visible") is True
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-routing-fallback.png"))
                    screenshot_names.append("assistant-routing-fallback.png")
                # Also verify v0.16.2 calm Vision Capability Hint in Agent Bar.
                fixture.update(
                    fallbackNotice="",
                    visionNotice="Using Antigravity (controls + OCR only) — sign in to Codex or add a Gemini Free key for screen vision.",
                )
                dry.refresh()
                QTest.qWait(110)
                assert dry.dock.rootObject().findChild(QObject, "dockVisionNoticeCard").property("visible") is True
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-vision-notice-v0162.png"))
                    screenshot_names.append("assistant-vision-notice-v0162.png")
                fixture.update(agentRouteId="", agentRouteLabel="", agentModelLabel="", fallbackNotice="", visionNotice="", agentRoutes=[])
                dry.dock.rootObject().setProperty("pickerOpen", False)
                mock_commands.heard = "Open YouTube and search lofi hip hop"
                fixture.update(
                    phase="checking", visible=True, runningTask=True, step=3, maxSteps=24,
                    title="Task · Step 3 of 24", message="Inspecting your screens…",
                    batchStep=2, batchTotal=3, batchLabel="Typing", handsFree=True,
                    queuedCount=1, queuedPrompts=["Check my calendar next"],
                    elevatedNotice="Task Manager is running as Administrator — click it yourself to continue.",
                )
                dry.refresh()
                QTest.qWait(110)
                assert dry.dock.isVisible() and (dry.dock.flags() & Qt.WindowDoesNotAcceptFocus)
                assert dry.dock.rootObject().findChild(QObject, "dockStatusLabel").property("text") == "Step 3 · Action 2/3 · Typing…"
                assert dry.dock.rootObject().findChild(QObject, "dockElevatedNoticeCard").property("visible") is True
                assert dry.dock.rootObject().findChild(QObject, "dockQueuedPromptsCard").property("visible") is True
                assert dry.dock.rootObject().findChild(QObject, "dockListeningWhileWorkingRow").property("visible") is True
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-working.png"))
                    screenshot_names.append("assistant-working.png")
                fixture.update(elevatedNotice="", handsFree=False, queuedCount=0, queuedPrompts=[], taskSeconds=7, taskPhase="act", canSteer=True, message="Typing · Display 2")
                dry.refresh()
                QTest.qWait(170)
                dock_root = dry.dock.rootObject()
                assert dock_root.findChild(QObject, "dockTaskPhases").property("visible")
                assert not dock_root.findChild(QObject, "dockHeardLabel").property("text")
                assert dock_root.property("taskPosition") == "Step 3 · Action 2/3"
                assert dock_root.property("stepReadout") == "Typing · Display 2"
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-acting.png"))
                    screenshot_names.append("assistant-acting.png")
                fixture.update(batchStep=0, batchTotal=0, batchLabel="", message="Checking the result",
                               taskPhase="check", taskSeconds=9)
                dry.refresh()
                QTest.qWait(170)
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-checking.png"))
                    screenshot_names.append("assistant-checking.png")
                fixture.update(askOnly=True, canSteer=False, taskPhase="plan", message="Preparing an answer", taskSeconds=67)
                dry.refresh()
                QTest.qWait(170)
                assert dock_root.property("taskTime") == "1m 7s"
                assert dock_root.property("taskPosition") == "Ask only · No input"
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-answering.png"))
                    screenshot_names.append("assistant-answering.png")
                fixture.update(askOnly=False, taskPhase="", taskSeconds=0)
                mock_commands.task_detail = "Calculated 47 × 13 = 611 in Calculator and copied to Notepad."
                fixture.update(
                    phase="result", visible=True, runningTask=False, step=0,
                    title="Desktop task", message="OpenAI (gpt-6.1-terra) reports completion · 4 actions",
                    replyKind="done", awaitingReply=False, pausedTask=False, persistentCard=False,
                    lastPrompt="Calculate 47 * 13 and copy to Notepad",
                    promptHistory=["Open Calculator", "Calculate 47 * 13 and copy to Notepad"],
                )
                dry.refresh()
                QTest.qWait(110)
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-result-quick-actions-v0163.png"))
                    screenshot_names.append("assistant-result-quick-actions-v0163.png")
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-reply.png"))
                    screenshot_names.append("assistant-reply.png")
                mock_commands.agent_reply = "The calculation is 611. Would you like a breakdown?"
                fixture.update(readingReply=True, handsFree=True, replyKind="reply", persistentCard=True,
                               message="Windows voice playing", conversationTurns=2, hasConversation=True)
                dry.refresh()
                QTest.qWait(150)
                assert "Reading aloud" in dry.dock.rootObject().property("replySecondary")
                read_button = dry.dock.rootObject().findChild(QQuickItem, "dockReadReplyButton")
                assert read_button.isVisible() and read_button.property("text") == "Stop"
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-reading.png"))
                    screenshot_names.append("assistant-reading.png")
                assert dry.dock.rootObject().findChild(QQuickItem, "listenAssistant").property("text") == "Talk"
                fixture.update(readingReply=False, handsFree=True, micPending=True, phase="listening")
                dry.refresh()
                QTest.qWait(80)
                assert "Mic paused" in dry.dock.rootObject().property("stepReadout")
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-talk.png"))
                    screenshot_names.append("assistant-talk.png")
                fixture.update(readingReply=False, handsFree=False, micPending=False)
                mock_commands.task_detail = ""
                mock_commands.agent_reply = "Which file should I update with the summary: Report_Q1.txt or Report_Q2.txt?"
                fixture.update(
                    phase="idle", visible=False, runningTask=False, step=0,
                    title="Ready", message="Task paused · More information needed",
                    replyKind="question", awaitingReply=True, pausedTask=False, persistentCard=True,
                    hasConversation=True, conversationTurns=1,
                )
                dry.refresh()
                QTest.qWait(110)
                assert dry.dock.rootObject().property("promptPlaceholder") == "Reply to CtrlSpeak…"
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-question.png"))
                    screenshot_names.append("assistant-question.png")
                fixture.update(phase="listening", visible=True, handsFree=True, followupActive=True,
                               followupSeconds=8, voiceDetected=False, message="Speak now or choose Type")
                dry.refresh()
                QTest.qWait(250)
                assert dry.dock.rootObject().property("hasResultBanner")
                assert "8s" in dry.dock.rootObject().property("stepReadout")
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-followup.png"))
                    screenshot_names.append("assistant-followup.png")
                fixture.update(phase="idle", visible=False, handsFree=False, followupActive=False, followupSeconds=0)
                mock_commands.agent_reply = "Choose Display, then look for Scale and layout in the right-hand pane."
                fixture.update(guideActive=True, guideStep=2, guideCount=2, replyKind="guide", awaitingReply=False,
                               guideNotice="Highlight selected · Next checks the result.", guideTouched=True)
                dry.refresh()
                QTest.qWait(130)
                assert dry.dock.rootObject().property("guiding")
                assert dry.dock.rootObject().findChild(QQuickItem, "dockGuideNextButton").isVisible()
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-guide.png"))
                    screenshot_names.append("assistant-guide.png")
                fixture.update(guideActive=False, guideStep=0, guideCount=0, guideNotice="", guideTouched=False)
                fixture.update(askOnly=True, replyKind="reply", awaitingReply=False)
                mock_commands.agent_reply = "The selected display is set to 125%. The recommended resolution is 2560 × 1440."
                dry.refresh()
                QTest.qWait(130)
                assert dry.dock.rootObject().property("askOnly")
                assert dry.dock.rootObject().findChild(QQuickItem, "dockAskOnlyButton").isVisible()
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-ask.png"))
                    screenshot_names.append("assistant-ask.png")
                fixture.update(askOnly=False)
                mock_commands.agent_reply = "Stopped after Step 4 of 24 on Chrome. Your form draft is still open."
                fixture.update(
                    replyKind="paused", awaitingReply=False, pausedTask=True, persistentCard=True,
                    message="Stopped · Check the app before trying again.",
                )
                dry.refresh()
                QTest.qWait(110)
                assert dry.dock.rootObject().property("promptPlaceholder") == "Continue or steer…"
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-paused.png"))
                    screenshot_names.append("assistant-paused.png")
                mock_commands.agent_reply = (
                    "Cloud Hosting is over budget by $520 ($1,420 spent vs $900 planned).\n"
                    "• Compute cluster scaled up during the March traffic spike (+$340).\n"
                    "• Storage snapshots retained past 30 days (+$180).\n"
                    "• All other categories (Payroll, Design, Analytics, Support) remain under budget.\n"
                    "• Suggested next step: archive stale snapshots and cap autoscale replicas at 4."
                )
                fixture.update(
                    replyKind="reply", awaitingReply=False, pausedTask=False, persistentCard=True,
                    hasConversation=True, conversationTurns=2, message="",
                )
                dry.refresh()
                QTest.qWait(110)
                assert dry.dock.rootObject().property("promptPlaceholder") == "Ask a follow-up…"
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-qa-scroll.png"))
                    screenshot_names.append("assistant-qa-scroll.png")
                from PySide6.QtCore import QMetaObject
                fixture.update(earlierReplies=["Compute and storage account for the difference.",
                                               "Which section of the budget should I compare?"], conversationTurns=6)
                dry.refresh()
                QTest.qWait(160)
                root = dry.dock.rootObject()
                assert root.property("canBrowse")
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-latest.png"))
                    screenshot_names.append("assistant-latest.png")
                assert QMetaObject.invokeMethod(root.findChild(QQuickItem, "dockEarlierReply"), "click")
                QTest.qWait(170)
                assert root.property("replyPrimary") == fixture["earlierReplies"][0]
                assert not root.findChild(QQuickItem, "dockReadReplyButton").isVisible()
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-earlier.png"))
                    screenshot_names.append("assistant-earlier.png")
                assert QMetaObject.invokeMethod(root.findChild(QQuickItem, "dockLatestReply"), "click")
                assert root.property("replyPrimary") == mock_commands.agent_reply
                fixture.pop("earlierReplies")
                mock_commands.agent_reply = ""
                mock_commands.task_detail = ""
                mock_commands.heard = ""
                fixture.update(
                    phase="listening", visible=True, handsFree=True, message="Esc pauses",
                    replyKind="", awaitingReply=False, pausedTask=False, persistentCard=False,
                    hasConversation=False, conversationTurns=0,
                )
                dry.refresh()
                QTest.qWait(100)
                if output:
                    assert dry.dock.grabWindow().save(str(output / "assistant-listening.png"))
                    screenshot_names.append("assistant-listening.png")
                fixture.update(phase="choose", choices=["Report A", "Report B"])
                dry.refresh()
                QTest.qWait(100)
                assert dry.panel.isVisible()
                fixture.update(phase="aiming", choices=[])
                dry.refresh()
                QTest.qWait(120)
                assert dry.pointer.isVisible() and dry.pointer.flags() & Qt.WindowTransparentForInput
                if output:
                    assert dry.pointer.grabWindow().save(str(output / "assistant-pointer.png"))
                    screenshot_names.append("assistant-pointer.png")
                fixture.update(phase="checking", visible=True, runningTask=True)
                dry.refresh()
                QTest.qWait(85)
                assert dry.pointer.isVisible() and dry.pointer.rootObject().property("landed")
                if output:
                    assert dry.pointer.grabWindow().save(str(output / "assistant-arrival.png"))
                    screenshot_names.append("assistant-arrival.png")
                fixture.update(phase="aiming", reducedMotion=True)
                dry.refresh()
                assert dry.pointer.rootObject().property("reducedMotion")
                fixture.update(phase="checking")
                dry.refresh()
                QTest.qWait(240)
                assert not dry.pointer.isVisible()
                fixture.update(runningTask=False, reducedMotion=False)
                # Verify per-monitor Skydive-style visual annotations overlay (box, curved arrow, callout).
                prim = app.primaryScreen()
                pgeom = prim.geometry()
                pdpr = float(prim.devicePixelRatio() or 1.0)
                px0, py0 = pgeom.x(), pgeom.y()
                fixture.update(
                    phase="idle", visible=False, choices=[],
                    annotations=[
                        {
                            "id": "v_box", "kind": "box", "screen": 1,
                            "rect": [px0 + round(80 * pdpr), py0 + round(120 * pdpr), round(220 * pdpr), round(84 * pdpr)],
                            "start": None, "end": None,
                            "labelRect": [px0 + round(80 * pdpr), py0 + round(68 * pdpr), round(220 * pdpr), round(38 * pdpr)],
                            "text": "Play / Pause control", "color": "aurora",
                            "placement": "above", "arrow": False, "curved": False,
                        },
                        {
                            "id": "v_arrow", "kind": "arrow", "screen": 1,
                            "rect": None,
                            "start": [px0 + round(450 * pdpr), py0 + round(230 * pdpr)],
                            "end": [px0 + round(308 * pdpr), py0 + round(162 * pdpr)],
                            "labelRect": [px0 + round(440 * pdpr), py0 + round(238 * pdpr), round(200 * pdpr), round(38 * pdpr)],
                            "text": "Curved pointer arrow", "color": "amber",
                            "placement": "below", "arrow": True, "curved": True,
                        },
                        {
                            "id": "v_callout", "kind": "callout", "screen": 1,
                            "rect": None,
                            "start": [px0 + round(210 * pdpr), py0 + round(360 * pdpr)],
                            "end": [px0 + round(280 * pdpr), py0 + round(440 * pdpr)],
                            "labelRect": [px0 + round(84 * pdpr), py0 + round(310 * pdpr), round(240 * pdpr), round(42 * pdpr)],
                            "text": "Click Fullscreen here", "color": "cyan",
                            "placement": "above", "arrow": True, "curved": False,
                        },
                    ],
                )
                dry.refresh()
                QTest.qWait(220)
                ann_frames = dry.grab_annotations()
                assert ann_frames, "Annotations overlay did not render"
                ann_img = next(iter(ann_frames.values()))
                assert not ann_img.isNull() and any(b != 0 for b in bytes(ann_img.constBits()))
                if output:
                    assert ann_img.save(str(output / "assistant-annotations.png"))
                    screenshot_names.append("assistant-annotations.png")
                    assert dry.dock.grabWindow().save(str(output / "assistant-dock-marks.png"))
                    screenshot_names.append("assistant-dock-marks.png")
                # Verify v0.16.1 spotlight scrim + circle ring + numbered step + pinned badge.
                fixture.update(
                    pinnedAnnotationCount=1, hasPinnedAnnotations=True,
                    annotations=[
                        {
                            "id": "v_step1", "kind": "step", "screen": 1, "stepNumber": 1,
                            "rect": [px0 + round(84 * pdpr), py0 + round(112 * pdpr), round(220 * pdpr), round(80 * pdpr)],
                            "targetRect": [px0 + round(84 * pdpr), py0 + round(112 * pdpr), round(220 * pdpr), round(80 * pdpr)],
                            "start": [px0 + round(194 * pdpr), py0 + round(238 * pdpr)],
                            "end": [px0 + round(194 * pdpr), py0 + round(196 * pdpr)],
                            "labelRect": [px0 + round(84 * pdpr), py0 + round(238 * pdpr), round(240 * pdpr), round(56 * pdpr)],
                            "text": "Click Export to save report", "color": "aurora",
                            "placement": "below", "arrow": True, "curved": False,
                            "spotlight": True, "pin": False,
                        },
                        {
                            "id": "v_circle", "kind": "circle", "screen": 1, "stepNumber": 0,
                            "rect": [px0 + round(450 * pdpr), py0 + round(130 * pdpr), round(84 * pdpr), round(84 * pdpr)],
                            "targetRect": [px0 + round(450 * pdpr), py0 + round(130 * pdpr), round(84 * pdpr), round(84 * pdpr)],
                            "start": None, "end": None,
                            "labelRect": [px0 + round(392 * pdpr), py0 + round(58 * pdpr), round(210 * pdpr), round(54 * pdpr)],
                            "text": "Toggle live sync here", "color": "cyan",
                            "placement": "above", "arrow": False, "curved": False,
                            "spotlight": True, "pin": True,
                        },
                    ],
                )
                dry.refresh()
                QTest.qWait(220)
                spot_frames = dry.grab_annotations()
                assert spot_frames, "Spotlight/circle/step overlay did not render"
                spot_img = next(iter(spot_frames.values()))
                assert not spot_img.isNull() and any(b != 0 for b in bytes(spot_img.constBits()))
                if output:
                    assert spot_img.save(str(output / "assistant-spotlight-v0161.png"))
                    screenshot_names.append("assistant-spotlight-v0161.png")
                fixture.update(annotations=[], pinnedAnnotationCount=0, hasPinnedAnnotations=False)
                # Five simultaneous steps on a dense toolbar. Render the real
                # overlay at the current screen scale, including reduced motion.
                marks = []
                for i, label in enumerate(("Open Display", "Choose a screen", "Select Scale", "Read the preview", "Keep changes")):
                    pos = px0 + round((pgeom.width() / 2 - 155 + i * 68) * pdpr)
                    y = py0 + round(pgeom.height() * .48 * pdpr)
                    marks.append(dict(id=f"step{i}", kind="box", screen=1,
                                      rect=[pos, y, round(45 * pdpr), round(31 * pdpr)],
                                      labelRect=[pos, y - 42, 124, 32], text=f"{i + 1}  ·  {label}",
                                      color=("blue", "purple", "cyan", "amber", "green")[i],
                                      placement="above", arrow=True, curved=False))
                fixture.update(annotations=marks, reducedMotion=True)
                dry.refresh()
                QTest.qWait(90)
                overlay = next(iter(dry.annotations.values()))
                assert overlay.rootObject().property("reducedMotion")
                rendered = overlay.rootObject().property("marks")
                assert len(rendered.toVariant() if hasattr(rendered, "toVariant") else rendered) == 5
                if output:
                    assert overlay.grabWindow().save(str(output / "assistant-dense-hints.png"))
                    screenshot_names.append("assistant-dense-hints.png")
                fixture.update(annotations=[], reducedMotion=False)
                dry.refresh()
                QTest.qWait(60)
                assert not dry.annotations
                fixture.update(phase="review", visible=True, title="Review task step",
                               message="Click · Send message  ·  Mail", runningTask=True,
                               seconds=23, number=71, rect=None, choices=[], steps=[])
                dry.refresh()
                QTest.qWait(220)
                assert dry.panel.isVisible()
                assert dry.dock.isVisible()
                assert not dry.panel.geometry().intersects(dry.dock.geometry())
                approve_step = dry.panel.rootObject().findChild(QQuickItem, "approveStepButton")
                assert approve_step and approve_step.property("text") == "Allow once"
                if output:
                    assert dry.panel.grabWindow().save(str(output / "assistant-review.png"))
                    screenshot_names.append("assistant-review.png")
                fixture.update(seconds=0)
                dry.refresh()
                assert not approve_step.isEnabled()
            finally:
                dry.dispose()
            from utils.qt_gui import QtTrayFlyout
            flyout = QtTrayFlyout(bridge=owner.bridge)
            try:
                flyout.toggle()
                QTest.qWait(110)
                assert flyout.is_open()
                assert flyout.window.rootObject().findChild(QObject, "askCtrlSpeakButton") is not None
                assert flyout.window.rootObject().findChild(QObject, "openCommandsButton") is not None
                assert flyout.window.rootObject().findChild(QObject, "trayKeyPhrasesToggle") is not None
                assert flyout.window.rootObject().findChild(QObject, "openKeyPhrasesButton") is not None
                if output:
                    tray_frame = flyout.window.grabWindow()
                    assert not tray_frame.isNull()
                    assert tray_frame.save(str(output / "tray-panel.png"))
                    screenshot_names.append("tray-panel.png")
            finally:
                flyout.dispose()
            if sys.platform == "win32" and not offscreen:
                verify_local_accessibility()
            window.setProperty("currentPage", "Capture")
            owner.bring_to_front()
            QTest.qWait(80)
            QTest.keyClick(window, Qt.Key.Key_Escape)
            QTest.qWait(80)
            assert not window.isVisible(), "Escape must hide the management window"
            owner.bring_to_front()
            QTest.qWait(80)
            assert window.isVisible(), "Hidden management window did not reopen"
            owner.close()
            QTest.qWait(80)
            assert not window.isVisible(), "Close must hide the management window"
            owner.bring_to_front()
            QTest.qWait(80)
            assert window.isVisible(), "Close/reopen created an unusable management window"
            assert len(owner.engine.rootObjects()) == 1, "Reopening must reuse one management QML root"
            assert not qml_errors, "QML errors:\n" + "\n".join(qml_errors)

            if not args.offscreen_layout_check:
                startup = [sys.executable, str(Path(__file__).resolve()), "--startup-check"]
                if output:
                    startup.extend(("--output-dir", str(output)))
                subprocess.run(startup, cwd=ROOT, check=True, timeout=40)
            if not offscreen:
                layout_check = [sys.executable, str(Path(__file__).resolve()), "--offscreen-layout-check"]
                if output:
                    layout_check.extend(("--output-dir", str(output / "offscreen-layouts")))
                subprocess.run(layout_check, cwd=ROOT, check=True, timeout=40)

            receipt = {
                "ok": True, "toolkit": "Qt Quick", "qt_version": qVersion(),
                "platform": app.platformName(), "offline": True,
                "pages": list(PAGES), "sizes": actual_sizes,
                "requested_sizes": [list(size) for size in SIZES], "screen": screen_receipt,
                "exact_large_layouts_offscreen": True,
                "qml_errors": qml_errors, "messages": messages,
                "hide_reopen": True, "normal_startup": not args.offscreen_layout_check, "screenshots": screenshot_names,
                "scope": ("Offscreen layouts" if offscreen else "Native pages") + " and lifecycle only; no microphone, provider, physical key or Windows wake test",
            }
            if output:
                (output / "aurora-verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt, sort_keys=True))
            if args.keep_open:
                window.resize(*sizes[0])
                owner.bring_to_front()
                app.exec()
            return 0
        finally:
            owner.dispose()
            app.processEvents()


if __name__ == "__main__":
    raise SystemExit(main())
