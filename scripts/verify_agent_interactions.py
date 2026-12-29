"""Drive the Agent Bar against one isolated disposable form. No provider or microphone."""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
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
        turns = []
        phases = set()

        def planner(key, model, payload, frame, valid):
            assert valid() and key == cmd.openai_key and model == "gpt-6.3-astra" and frame.width > 0
            active = desktop.foreground()
            assert (active.pid, active.hwnd) == (proc.pid, hwnd), active
            state = json.loads(payload)
            controls = state["current_screen"]["controls"]
            turns.append(len(controls))
            if len(turns) == 1:
                field = next((r for r in controls if r["role"] == "edit" and r["label"] == "City filter"), None)
                assert field, [(r["role"], r["label"]) for r in controls]
                x, y = field["grid"]
                if mode == "serial":
                    return dict(action=f"click {x} {y}", expect="City filter focused", review=False)
                return dict(action=f"click {x} {y}", steps=['type "lilac"', "press enter"],
                            expect="Found lilac", review=False)
            if mode == "serial" and len(turns) == 2:
                return dict(action='type "lilac"', expect="Query entered", review=False)
            if mode == "serial" and len(turns) == 3:
                return dict(action="press enter", expect="Found lilac", review=False)
            assert len(turns) == (4 if mode == "serial" else 2)
            if mode in ("normal", "serial"):
                assert any(c["label"] == "Found lilac" for c in controls), controls
                return dict(action='done "Found lilac"', expect="result visible", review=False)
            assert "skipped" in str(state["previous_steps"]).lower(), state["previous_steps"]
            return dict(action='reply "Focus changed."', expect="No more input", review=False)

        # CI runs elevated. Only our child process is admitted. The planner
        # boundary is stubbed. UIA, capture, pointer, keyboard and focus are real.
        with patch.object(win, "_ordinary_process", lambda pid: pid == proc.pid), \
             patch.object(task_model.task_openai, "next_action", planner):
            panel.refresh()
            qt.processEvents()
            begin = time.monotonic()
            panel.dock.rootObject().submitPrompt.emit("Task: Search for lilac in the city filter")
            limit = begin + 32
            while cmd.busy() and time.monotonic() < limit:
                qt.processEvents()
                cmd.poll()
                panel.refresh()
                if panel.last.get("taskPhase"):
                    phases.add(panel.last["taskPhase"])
                time.sleep(.01)
            elapsed = time.monotonic() - begin
            assert not cmd.busy(), cmd.phase
            qt.processEvents()
            log = folder/"events.jsonl"
            entries = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
            kinds = [e[0] for e in entries]
            report = json.loads(cmd.task_report() or "{}")
            print("Native sequence", mode, "events", kinds, "turns", turns, "time", round(elapsed,2),
                  "stages", sorted(phases), "outcome", cmd.message, "report", report)
            assert kinds.count("pointer") == 1 and len(turns) == (4 if mode == "serial" else 2)
            assert not any(e[2] for e in entries)
            assert "wrong enter" not in kinds and "wrong text" not in kinds
            assert report["batches"] == int(mode != "serial")
            assert report["interruptedBatches"] == int(mode in ("on-click", "on-text"))
            if mode in ("normal", "serial"):
                assert report["result"] == "done" and report["actions"] == ["click", "type", "key"]
                assert report["turns"] == len(turns) and not report["replans"]
                assert kinds.count("search") == 1 and entries[-1] == ["search", "lilac", ""]
            elif mode == "on-click":
                assert kinds == ["pointer"]
            else:
                assert entries[-1] == ["input", "lilac", ""] and "search" not in kinds
            print("Passed", mode, "scale", os.environ["QT_SCALE_FACTOR"], flush=True)
            return report["totalMs"]
    finally:
        if panel:
            panel.dispose()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    assert sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true"
    if len(sys.argv) == 4 and sys.argv[1] == "form":
        form(Path(sys.argv[2]), sys.argv[3])
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            os.environ.update(APPDATA=temp, LOCALAPPDATA=temp, OPENAI_API_KEY="")
            from PySide6.QtWidgets import QApplication
            qt = QApplication([])
            qt.setQuitOnLastWindowClosed(False)
            for mode in ("normal", "on-click", "on-text"):
                one(qt, Path(temp)/mode, mode)
            # Measure the same form with the same pointer pace after setup.
            # Alternate order so neither path always benefits from a hot cache.
            times = {"serial": [], "normal": []}
            for pair in range(6):
                order = ["normal", "serial"] if pair % 2 else ["serial", "normal"]
                for mode in order:
                    ms = one(qt, Path(temp)/f"{pair}-{mode}", mode)
                    times[mode].append(ms)
            result = {"scale": os.environ["QT_SCALE_FACTOR"], "times": times,
                      "serial": statistics.median(times["serial"]), "batch": statistics.median(times["normal"])}
            print("Offline paired milliseconds", json.dumps(result), flush=True)
