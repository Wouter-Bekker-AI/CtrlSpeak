"""Check synthetic voice and typed continuity on one isolated disposable form. No provider or microphone."""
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
        from utils.dictation_integration import DesktopDictationController
        host.commands = cmd
        controller = DesktopDictationController(host)
        turns = []
        log = folder/"events.jsonl"
        root = panel.dock.rootObject()

        def response(action):
            return dict(action=action, expect="Inspect results", review=False)

        from utils import voice_commands
        import logging
        host.logger=logging.getLogger("isolated-voice")
        host.RATE=16000
        host.settings["assistant_voice_followups"]=True
        host.create_recording_file_path=lambda:folder/"synthetic.wav"
        host.cleanup_recording_file=lambda path:path.unlink(missing_ok=True)
        host._set_pyaudio_capture_pending=lambda pending:None
        host._dictation_controller=controller
        host.listener=controller.mouse=SimpleNamespace(is_alive=lambda:True)
        controller.mouse_ready=True
        speech=threading.Event()
        release=threading.Event()
        capture=[]
        recognized=[]
        audio_end=threading.Event()

        def record(path,stop,endpoint):
            capture.append(cmd.serial)
            print('Capture',len(capture), 'countdown', cmd.snapshot()['followupSeconds'],flush=True)
            if len(capture)==1:
                assert stop.wait(6)
                path.write_bytes(bytes([0,32])*8000)
            elif len(capture)==2:
                assert cmd.snapshot()['followupActive']
                quiet=bytes(3200)
                voice=bytes([0,32])*1600
                for chunk in [quiet]*3+[voice]*6:
                    assert endpoint(chunk) is None
                assert cmd.snapshot()['voiceDetected']
                speech.set()
                assert release.wait(5)
                for _ in range(20):
                    pcm=endpoint(quiet)
                    if pcm:
                        path.write_bytes(pcm)
                        return
                raise AssertionError("endpoint")
            else:
                assert len(capture)==3 and cmd.snapshot()['followupActive']
                assert stop.wait(9)
                audio_end.set()
        host.record_audio=record

        def recognize(path,event,host):
            assert not event.is_set() and path.stat().st_size>=128
            recognized.append(path.stat().st_size)
            return (["Describe these fields","The top one"][len(recognized)-1],"Synthetic")

        def planner(key,model,payload,frame,valid):
            assert valid() and key==cmd.openai_key and frame.width>0
            active=desktop.foreground()
            assert (active.pid,active.hwnd)==(proc.pid,hwnd)
            state=json.loads(payload)
            assert state["interaction"]=="ask_only"
            controls=state["current_screen"]["controls"]
            assert any(c["label"]=="City filter" for c in controls)
            turns.append(len(controls))
            if len(turns)==1:
                return response('say "Which field?"')
            if len(turns)==2:
                assert state["conversation"]["pending_question"]=="Which field?"
                return response('reply "The top field filters cities."')
            assert len(turns)==3 and state["conversation"]["turns"][-1]["text"]=="The top field filters cities."
            return response('reply "City filter is the label."')

        def tick(span=.12):
            deadline=time.monotonic()+span
            while time.monotonic()<deadline:
                qt.processEvents()
                panel.refresh()
                time.sleep(.01)

        def until(test,stage):
            deadline=time.monotonic()+12
            while not test() and time.monotonic()<deadline:
                tick(.04)
            print(stage,cmd.phase,cmd.message,len(capture),len(recognized),len(turns),flush=True)
            assert test(),stage

        def click(name):
            item=root.findChild(QObject,name)
            assert item and item.isVisible() and item.isEnabled(),(name,cmd.phase)
            at=item.mapToScene(QPointF(item.width()/2,item.height()/2)).toPoint()
            assert 0<at.x()<panel.dock.width() and 0<at.y()<panel.dock.height()
            QTest.mouseClick(panel.dock,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,at)
            tick()

        with patch.object(win,"_ordinary_process",lambda pid:pid==proc.pid), \
             patch.object(task_model.task_openai,"next_action",planner), \
             patch.object(voice_commands,"recognize",recognize):
            controller.monitor.start()
            try:
                tick()
                click("dockAskOnlyButton")
                assert cmd.ask_only
                assert controller.command_edge("f8",True)
                until(lambda:len(capture)==1,"F8 down")
                tick(.4)
                assert controller.command_edge("f8",False)
                until(speech.is_set,"Follow-up speech detected")
                assert cmd.snapshot()["voiceDetected"] and cmd.conversation_card()["reply"]=="Which field?"
                release.set()
                until(lambda:len(capture)==3,"Next automatic follow-up")
                tick(.13)
                assert cmd.conversation_card()["reply"]=="The top field filters cities."
                assert root.property("timedFollowup")
                click("dockTypeOverrideButton")
                until(lambda:audio_end.is_set() and root.property("inputActive"),"Type takeover")
                assert not cmd.busy() and not cmd.assistant.live and not cmd.snapshot()["followupActive"]
                item=root.findChild(QObject,"dockPromptInput")
                for key in (Qt.Key.Key_N,Qt.Key.Key_A,Qt.Key.Key_M,Qt.Key.Key_E):
                    QTest.keyClick(panel.dock,key)
                tick()
                assert item.property("text").lower()=="name",item.property("text")
                QTest.keyClick(panel.dock,Qt.Key.Key_Return)
                until(lambda:len(turns)==3 and not cmd.busy(),"Typed reply")
                tick(.8)
                assert cmd.conversation_card()["reply"]=="City filter is the label."
                assert cmd.ask_only and not cmd.assistant.live and not cmd.snapshot()["followupActive"]
                assert len(recognized)==2 and len(capture)==3
                assert not (folder/"synthetic.wav").exists() and not log.exists()
                print("Passed F8 handler, VAD follow-up, automatic restart, QML Type, typed Return, cleanup and no extra submission",os.environ["QT_SCALE_FACTOR"],flush=True)
            finally:
                controller.stop.set()
                controller.monitor.join(2)
                release.set()
                cmd.cancel()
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
            one(qt,Path(temp)/"voice","voice")
