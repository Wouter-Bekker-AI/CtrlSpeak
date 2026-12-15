"""Setup regressions without model downloads, microphones or user settings."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.core_headless
@pytest.mark.parametrize("saved_mode", ["client", "client_server"])
def test_saved_mode_never_reopens_first_run_picker(monkeypatch, saved_mode):
    from utils import qt_gui, system

    model_checks = []
    monkeypatch.setattr(system, "load_settings", lambda: None)
    monkeypatch.setitem(system.settings, "mode", saved_mode)
    monkeypatch.setattr(qt_gui, "prompt_initial_mode", lambda: pytest.fail("Saved mode prompted again"))
    monkeypatch.setattr(qt_gui, "_ensure_server_mode_model_ready", lambda: model_checks.append(True) or True)
    qt_gui.ensure_mode_selected()
    assert model_checks == ([True] if saved_mode == "client_server" else [])


@pytest.mark.core_headless
def test_model_confirmation_failure_is_not_download_consent(monkeypatch):
    from utils import models

    def unavailable():
        raise RuntimeError("No desktop")

    monkeypatch.setattr(models, "_require_setup_application", unavailable)
    assert not models._prompt_for_model_install("small")
    assert models._prompt_for_model_install("small", auto_accept=True)


@pytest.mark.core_headless
def test_server_setup_checks_selected_model_again_after_download(monkeypatch):
    from utils import models, qt_gui

    calls = []
    present = iter([False, False])
    monkeypatch.setattr(models, "get_current_model_name", lambda: "large-v3")
    monkeypatch.setattr(models, "model_store_path_for", lambda name: Path("models") / name)
    monkeypatch.setattr(models, "model_files_present", lambda path: calls.append(path) or next(present))
    monkeypatch.setattr(models, "download_model_with_gui", lambda name, **options: calls.append((name, options)) or True)
    assert not qt_gui._ensure_server_mode_model_ready()
    assert calls == [Path("models/large-v3"), ("large-v3", {"block_during_download": True}), Path("models/large-v3")]


@pytest.mark.core_headless
@pytest.mark.parametrize("approved", [False, True])
def test_missing_server_requires_owner_confirmation_before_worker_initialization(monkeypatch, approved):
    from utils import models, system

    calls = []
    monkeypatch.setattr(models, "CLIENT_ONLY_BUILD", False)
    monkeypatch.setitem(models.settings, "mode", "client")
    monkeypatch.setattr(models, "_run_setup_on_gui", lambda callback: approved)
    monkeypatch.setattr(models, "save_settings", lambda: calls.append("save"))
    monkeypatch.setattr(models, "notify", lambda *args: None)
    monkeypatch.setattr(system, "notify", lambda *args: None)
    monkeypatch.setattr(system, "start_server", lambda: calls.append("start"))
    monkeypatch.setattr(models, "initialize_transcriber", lambda **options: calls.append(options) or object())
    monkeypatch.setattr(models, "transcribe_local", lambda *args, **kwargs: "transcript")
    result = models.handle_missing_server("unused.wav", play_feedback=False)
    assert result == ("transcript" if approved else None)
    assert calls == (["save", {"force": True, "interactive": False}, "start"] if approved else [])
    assert models.settings["mode"] == ("client_server" if approved else "client")


@pytest.mark.full_gui
def test_native_qt_setup_event_loop_and_terminal_states(tmp_path):
    """Use actual Qt in a subprocess so native GUI ownership cannot leak."""
    env = os.environ.copy()
    env.update(QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software",
               XDG_CONFIG_HOME=str(tmp_path), APPDATA=str(tmp_path))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--native"],
        cwd=Path(__file__).resolve().parents[2], env=env,
        capture_output=True, text=True, timeout=25,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Qt setup: responsive success, cancel, failure, backlog and owner checks passed" in result.stdout


def _native_checks():
    import queue
    import runpy
    import threading

    repository = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repository))
    # These are the suite's existing audio/tray/clipboard stubs. Qt itself is real.
    runpy.run_path(str(repository / "tests/conftest.py"))
    from PySide6.QtCore import QEventLoop, QTimer, Qt
    from PySide6.QtWidgets import QApplication
    from utils import models

    def no_tk(*args, **kwargs):
        raise AssertionError("Setup must never create a Tk root")

    sys.modules["tkinter"].Tk = no_tk
    app = QApplication(["CtrlSpeak setup test"])
    app.setQuitOnLastWindowClosed(False)
    app_quits = []
    app.aboutToQuit.connect(lambda: app_quits.append(True))

    class DownloadProcess:
        def __init__(self, *, alive=True, exitcode=None):
            self.alive = alive
            self.exitcode = exitcode
            self.terminations = 0

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminations += 1
            self.alive = False
            self.exitcode = -15

    def run(window):
        # A timer must still run inside the modal dialog; also bound any hang.
        ticks = []
        heartbeat = QTimer()
        heartbeat.setInterval(10)
        heartbeat.timeout.connect(lambda: ticks.append(True))
        deadline = QTimer()
        deadline.setSingleShot(True)
        deadline.timeout.connect(window.request_cancel)
        heartbeat.start()
        deadline.start(4000)
        try:
            outcome = window.run()
        finally:
            heartbeat.stop()
            deadline.stop()
        assert ticks, "Setup blocked the application's Qt event dispatcher"
        assert QApplication.instance() is app
        assert not app_quits, "Closing setup must not quit the desktop owner"
        return outcome

    progress = queue.Queue()
    process = DownloadProcess()
    window = models.WelcomeWindow("small", progress, process)
    progress.put(("stage", "<b>Plain-text status</b>"))
    progress.put(("progress", 50, 100))
    window._poll_queue()
    assert window.progress.value() == 50
    assert window.status_label.textFormat() == Qt.PlainText
    QTimer.singleShot(150, lambda: progress.put(("done",)))
    assert run(window) == ("success", None)
    assert process.terminations == 0

    progress = queue.Queue()
    progress.put(("error", "a private worker error must not become UI text"))
    window = models.WelcomeWindow("CUDA runtime files", progress, DownloadProcess(alive=False, exitcode=0))
    outcome, error = run(window)
    assert outcome == "error" and "private" not in error

    process = DownloadProcess()
    window = models.WelcomeWindow("small", queue.Queue(), process)
    QTimer.singleShot(50, window.cancel_button.click)
    assert run(window) == ("cancelled", None)
    assert process.terminations == 1
    window.request_cancel()
    assert process.terminations == 1

    # Caught downloader errors can exit with code 0: only a terminal queue
    # message proves success. An empty/closed channel must not be accepted.
    window = models.WelcomeWindow("small", queue.Queue(), DownloadProcess(alive=False, exitcode=0))
    outcome, error = run(window)
    assert outcome == "error" and "stopped before completion" in error

    # A backlog takes more than the process-exit grace period to drain, while
    # each tick remains bounded. The queued done marker must still win.
    progress = queue.Queue()
    for value in range(1100):
        progress.put(("progress", value, 1100))
    progress.put(("done",))
    window = models.WelcomeWindow("small", progress, DownloadProcess(alive=False, exitcode=0))
    assert run(window) == ("success", None)

    failures = []
    def attempt_worker_ui():
        try:
            models._require_setup_application()
        except RuntimeError as exc:
            failures.append(str(exc))
    worker = threading.Thread(target=attempt_worker_ui)
    worker.start()
    worker.join(1)
    assert failures == ["Setup dialogs must run on the main GUI thread"]
    # The same production queue can service a worker's setup request on the
    # Qt owner without constructing a second application or pumping in worker.
    from utils import qt_gui
    qt_gui.ensure_management_ui_thread()
    owner_results = []
    owner_loop = QEventLoop()
    def request_owner():
        owner_results.append(models._run_setup_on_gui(
            lambda: threading.current_thread() is threading.main_thread()))
    worker = threading.Thread(target=request_owner)
    worker.start()
    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(lambda: owner_loop.quit() if owner_results else None)
    poll.start()
    QTimer.singleShot(2000, owner_loop.quit)
    owner_loop.exec()
    poll.stop()
    worker.join(1)
    assert owner_results == [True]
    print("Qt setup: responsive success, cancel, failure, backlog and owner checks passed")


if __name__ == "__main__" and "--native" in sys.argv:
    _native_checks()
