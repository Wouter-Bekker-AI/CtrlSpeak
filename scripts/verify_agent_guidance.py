"""Exercise read-only interactions on one isolated disposable form. No provider or microphone."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def form(folder, mode):
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QVBoxLayout, QWidget
    qt = QApplication([])
    widget = QWidget()
    widget.setWindowFlag(Qt.WindowStaysOnTopHint, True)
    widget.setWindowTitle("CtrlSpeak isolated search fixture")
    layout = QVBoxLayout(widget)
    log = folder/"events.jsonl"

    def record(event):
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps([event, query.text(), adjacent.text()]) + "\n")

    class Search(QLineEdit):
        def mousePressEvent(self, event):
            super().mousePressEvent(event)
            record("pointer")
            if mode == "on-click":
                QTimer.singleShot(0, adjacent.setFocus)

    query, adjacent, result = Search(), QLineEdit(), QLabel("No results")
    for editor, name in ((query, "City filter"), (adjacent, "Other field")):
        editor.setAccessibleName(name)
        editor.setMinimumHeight(35)
        layout.addWidget(QLabel(name))
        layout.addWidget(editor)
    layout.addWidget(result)
    result.setMinimumHeight(55)
    result.setFocusPolicy(Qt.StrongFocus)

    def changed(text):
        record("input")
        if mode == "on-text" and text == "lilac":
            QTimer.singleShot(0, adjacent.setFocus)

    def submit():
        record("search")
        result.setText("Found lilac")
        result.setStyleSheet("background: #108358; color: white; font-size: 22px")
        result.setAccessibleName("Found lilac")

    query.textEdited.connect(changed)
    query.returnPressed.connect(submit)
    adjacent.textEdited.connect(lambda: record("wrong text"))
    adjacent.returnPressed.connect(lambda: record("wrong enter"))
    widget.setGeometry(80, 65, 395, 270)
    widget.show()
    widget.activateWindow()
    result.setFocus()
    QTimer.singleShot(200, lambda: (folder/"ready").write_text(str(int(widget.winId()))))
    QTimer.singleShot(60000, qt.quit)
    qt.exec()


def one(qt, folder, mode):
    from utils import command_desktop as desktop, screen_windows as win, task_model
    from utils.command_panel import CommandPanel
    from utils.voice_commands import Commands
    assert folder.parent == Path(os.environ["APPDATA"])
    folder.mkdir()
    proc = subprocess.Popen([sys.executable, __file__, "form", str(folder), mode])
    panel = None
    try:
        limit = time.monotonic() + 10
        while not (folder/"ready").exists() and time.monotonic() < limit:
            assert proc.poll() is None
            qt.processEvents()
            time.sleep(.02)
        hwnd = int((folder/"ready").read_text())
        target = desktop.foreground()
        assert target and (target.pid, target.hwnd) == (proc.pid, hwnd), target
        host = SimpleNamespace(settings={}, client_enabled=True, _transcription_state_lock=threading.RLock(),
                               is_transcription_busy=lambda: False)
        cmd = Commands(host, desktop)
        cmd.configure(True, True, True, "f8")
        cmd.openai_key = "sk-synthetic-offline"
        cmd.set_task_provider("openai", "gpt-6.3-astra")
        cmd.assistant.enabled = cmd.assistant.tasks = True
        panel = CommandPanel(cmd)
        from PySide6.QtCore import QObject, QPointF, Qt
        from PySide6.QtTest import QTest
        import ctypes as c
        from ctypes import wintypes as w
        from utils.dictation_integration import DesktopDictationController
        host.commands = cmd
        controller = DesktopDictationController(host)
        turns = []
        log = folder/"events.jsonl"
        root = panel.dock.rootObject()

        def response(action):
            return dict(action=action, expect="Inspect results", review=False)

        def planner(key, model, payload, frame, valid):
            assert valid() and key == cmd.openai_key and frame.width > 0
            active = desktop.foreground()
            assert (active.pid, active.hwnd) == (proc.pid, hwnd), active
            state = json.loads(payload)
            controls = state["current_screen"]["controls"]
            first = next(r for r in controls if r["role"] == "edit" and r["label"] == "City filter")
            other = next(r for r in controls if r["role"] == "edit" and r["label"] == "Other field")
            turns.append(len(controls))
            print("Decision", len(turns), "controls", len(controls), state.get("interaction"),flush=True)
            if len(turns) <= 3:
                assert state["interaction"] == "ask_only"
                if len(turns)==1:
                    return response('reply "Two text fields are visible."')
                if len(turns)==2:
                    assert state["conversation"]["turns"][-1]["text"] == "Two text fields are visible."
                    return response('reply "City filter is first."')
                # A planner response must never be able to turn a follow-up into a click.
                return response("click %s %s" % tuple(first["grid"]))
            assert state["guide"]["mode"]=="show_only"
            if len(turns)==4:
                return response('step 1 #%s "Select City filter"' % first["id"])
            if len(turns)==5:
                assert state["guide"]["user_clicked_highlight"] and first.get("focused")
                return response('step 2 #%s "Find the other field"' % other["id"])
            assert len(turns)==6
            return response('done "Other field"')

        def tick(ms=150):
            deadline = time.monotonic()+ms/1000
            while True:
                qt.processEvents()
                cmd.poll()
                panel.refresh()
                if time.monotonic()>=deadline:
                    break
                time.sleep(.012)

        def settle():
            until=time.monotonic()+15
            while cmd.busy() and time.monotonic()<until:
                tick(30)
            tick()
            print('Settled', cmd.phase, cmd.message, 'view', panel.dock.width(),panel.dock.height(),flush=True)
            assert not cmd.busy()

        def click(name):
            item=root.findChild(QObject,name)
            assert item and item.isVisible() and item.isEnabled(), (name,panel.dock.size(),cmd.phase)
            point=item.mapToScene(QPointF(item.width()/2,item.height()/2)).toPoint()
            assert 0<point.x()<panel.dock.width() and 0<point.y()<panel.dock.height(), (name,point,panel.dock.size())
            QTest.mouseClick(panel.dock,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,point)
            settle()
            print("Clicked",name,flush=True)

        def submit(text):
            root.submitPrompt.emit(text)
            settle()

        with patch.object(win, "_ordinary_process", lambda pid: pid == proc.pid), \
             patch.object(task_model.task_openai,"next_action",planner):
            tick()
            click("dockAskOnlyButton")
            assert cmd.ask_only
            submit("How many fields?")
            assert cmd.conversation_card()["reply"]=="Two text fields are visible."
            submit("Which is first?")
            assert cmd.conversation_card()["reply"]=="City filter is first."
            click("dockEarlierReply")
            assert root.property("browsing") and root.property("replyOffset")==1
            click("dockLatestReply")
            assert not root.property("browsing") and len(turns)==2
            submit("Click it for me")
            assert cmd.ask_only and len(turns)==3 and not log.exists()
            click("dockAskOnlyButton")
            assert not cmd.ask_only and not cmd.conversation_context()
            print("Passed Ask only, local history, forbidden click and exit",flush=True)
            submit("Guide me through finding the two input fields")
            assert cmd.snapshot()["guideStep"]==1 and cmd.annotations and not log.exists()
            assert len(panel.grab_annotations())==1
            box=cmd.annotations[0]["rect"]
            x,y=box[0]+box[2]//2,box[1]+box[3]//2
            u=c.windll.user32
            u.WindowFromPoint.argtypes=[w.POINT]
            u.WindowFromPoint.restype=w.HWND
            u.GetAncestor.argtypes=[w.HWND,w.UINT]
            u.GetAncestor.restype=w.HWND
            assert u.GetAncestor(u.WindowFromPoint(w.POINT(x,y)),2)==hwnd,(box,cmd.dock_rect)
            assert u.SetCursorPos(x,y)
            assert u.GetAncestor(u.WindowFromPoint(w.POINT(x,y)),2)==hwnd and proc.poll() is None
            u.mouse_event(2,0,0,0,0)
            u.mouse_event(4,0,0,0,0)
            # Deliver the user's down event to the physical-click handler explicitly.
            # Windows flags synthetic mouse input and such events would be ignored by a live hook.
            controller._click(x,y,SimpleNamespace(name='left'),True)
            tick()
            assert cmd.guide.touched and not cmd.annotations and not panel.annotations
            assert len(turns)==4 and log.read_text().splitlines()==[json.dumps(["pointer","",""])]
            click("dockGuideNextButton")
            assert len(turns)==5 and cmd.snapshot()["guideStep"]==2 and cmd.annotations
            click("dockGuideBackButton")
            assert cmd.snapshot()["guideStep"]==1 and not cmd.annotations
            click("dockGuideNextButton")
            assert len(turns)==5 and cmd.snapshot()["guideStep"]==2 and not cmd.annotations
            click("dockGuideNextButton")
            assert cmd.snapshot()["guideComplete"] and len(turns)==6
            click("dockGuideEndButton")
            assert not cmd.guide and not cmd.annotations and not panel.annotations
            assert log.read_text().splitlines()==[json.dumps(["pointer","",""])]
            print("Passed live UIA guide, click-through hint, user click, local review, fresh recheck and exit",
                  os.environ["QT_SCALE_FACTOR"], flush=True)
    finally:
        if panel:
            panel.dispose()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)

if __name__ == "__main__":
    assert sys.platform=="win32" and os.environ.get("GITHUB_ACTIONS")=="true"
    if len(sys.argv)==4 and sys.argv[1]=="form":
        form(Path(sys.argv[2]),sys.argv[3])
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            os.environ.update(APPDATA=temp,LOCALAPPDATA=temp,OPENAI_API_KEY="")
            from PySide6.QtWidgets import QApplication
            qt=QApplication([])
            qt.setQuitOnLastWindowClosed(False)
            one(qt,Path(temp)/"guide","guide")
