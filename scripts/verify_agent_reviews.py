"""Test action reviews against a disposable button that only increments a counter. No real actions."""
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
    from PySide6.QtCore import QTimer,Qt
    from PySide6.QtWidgets import QApplication,QWidget,QVBoxLayout,QPushButton,QLabel
    qt=QApplication([])
    widget=QWidget()
    widget.setWindowFlag(Qt.WindowStaysOnTopHint,True)
    widget.setWindowTitle("Isolated local counter")
    layout=QVBoxLayout(widget)
    button=QPushButton("Send message")
    button.setMinimumHeight(76)
    result=QLabel("Local counter zero")
    result.setMinimumHeight(45)
    layout.addWidget(button)
    layout.addWidget(result)
    def count():
        with (folder/'counter').open('a') as f:
            print(button.text(),file=f)
        result.setText("Local counter one")
        result.setAccessibleName("Local counter one")
        result.setStyleSheet("background: green; color: white; font-size: 21px;")
    button.clicked.connect(count)
    def refresh():
        if (folder/'replace').exists() and not (folder/'changed').exists():
            button.setText("Different action")
            button.setAccessibleName("Different action")
            button.setStyleSheet("background: #951530; color: white; font-size: 22px;")
            (folder/'changed').write_text("ok")
    timer=QTimer()
    timer.timeout.connect(refresh)
    timer.start(30)
    widget.setGeometry(72,55,335,175)
    widget.show()
    widget.activateWindow()
    QTimer.singleShot(250,lambda:(folder/'ready').write_text(str(int(widget.winId()))))
    QTimer.singleShot(60000,qt.quit)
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

        def planner(key,model,payload,frame,valid):
            assert valid() and key==cmd.openai_key and frame.width>0
            active=desktop.foreground()
            assert (active.pid,active.hwnd)==(proc.pid,hwnd)
            controls=json.loads(payload)["current_screen"]["controls"]
            turns.append(len(controls))
            if len(turns)==1:
                action=next(r for r in controls if r["role"]=="button" and r["label"]=="Send message")
                return response("click %s %s"%tuple(action["grid"]))
            assert len(turns)==2 and mode!="cancel"
            if mode=="changed":
                return response('reply "The button changed"')
            assert any(row['label']=='Local counter one' for row in controls)
            return response('done "Local counter one"')

        def tick(seconds=.16):
            end=time.monotonic()+seconds
            while time.monotonic()<end:
                qt.processEvents()
                cmd.poll()
                panel.refresh()
                time.sleep(.012)
        def until(check,stage):
            end=time.monotonic()+14
            while not check() and time.monotonic()<end:
                tick(.04)
            print(mode,stage,cmd.phase,cmd.message,turns,flush=True)
            assert check(),stage

        with patch.object(win,"_ordinary_process",lambda pid:pid==proc.pid),              patch.object(task_model.task_openai,"next_action",planner):
            tick()
            root.submitPrompt.emit("Task: Try the counter button")
            until(lambda: cmd.phase=="review" or not cmd.busy(),"Required local review")
            tick()
            counter=folder/"counter"
            assert cmd.phase=="review" and "Send message" in cmd.message
            assert not counter.exists() and len(turns)==1 and panel.panel.isVisible()
            number=cmd.serial
            assert not cmd.approve(number-1)
            action=panel.panel.rootObject().findChild(QObject,"reviewAction")
            assert action.isVisible() and "Send message" in action.property("text")
            if mode=="changed":
                (folder/"replace").write_text("yes")
                until((folder/"changed").exists,"Button replaced")
                tick(.4)
            key="cancelStepButton" if mode=="cancel" else "approveStepButton"
            button=panel.panel.rootObject().findChild(QObject,key)
            assert button.isVisible() and button.isEnabled()
            assert button.property("text")==("Cancel" if mode=="cancel" else "Allow once")
            point=button.mapToScene(QPointF(button.width()/2,button.height()/2)).toPoint()
            assert 0<point.x()<panel.panel.width() and 0<point.y()<panel.panel.height()
            ax,ay,ww,hh=cmd.panel
            ratio=panel.panel.devicePixelRatio()
            controller._click(ax+round(point.x()*ratio),ay+round(point.y()*ratio),SimpleNamespace(name="left"),True)
            assert cmd.phase=="review" and cmd.serial==number
            QTest.mouseClick(panel.panel,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,point)
            assert not cmd.approve(number)
            tick()
            until(lambda: not cmd.busy() or cmd.phase=="review","Finished")
            if cmd.phase=="review":
                assert cmd.serial!=number and not cmd.approve(number)
                cmd.cancel()
            tick(.2)
            events=counter.read_text().splitlines() if counter.exists() else []
            assert events==(["Send message"] if mode=="approved" else []),events
            if mode=="approved":
                assert len(turns)==2 and json.loads(cmd.task_report())['result']=='done'
            print("Local review passed",mode,"button events",len(events),"scale",os.environ["QT_SCALE_FACTOR"],flush=True)
    finally:
        if panel:
            panel.dispose()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)

if __name__=="__main__":
    assert sys.platform=="win32" and os.environ.get("GITHUB_ACTIONS")=="true"
    if len(sys.argv)==4 and sys.argv[1]=="form":
        form(Path(sys.argv[2]),sys.argv[3])
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            os.environ.update(APPDATA=temp,LOCALAPPDATA=temp,OPENAI_API_KEY="")
            from PySide6.QtWidgets import QApplication
            qt=QApplication([])
            qt.setQuitOnLastWindowClosed(False)
            for mode in ("cancel","changed","approved"):
                one(qt,Path(temp)/mode,mode)
