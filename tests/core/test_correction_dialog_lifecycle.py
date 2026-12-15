"""Qt corrections preserve job/configuration ownership and bounded safe errors.

The former Tk dialog is now a scrollable page. These tests exercise the real
queued Qt completion path against a fake gateway; no capture/service calls.
"""
import os
import threading
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from utils import qt_bridge
from utils.transcription_backend import BackendConfig

pytestmark = pytest.mark.core_headless


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication(["correction-tests"])
    app.setQuitOnLastWindowClosed(False)
    return app


def spin_until(predicate, timeout=2.):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate(), "Qt completion did not settle"


@pytest.fixture
def bridge(qt_app, monkeypatch):
    config = BackendConfig(backend="api", api_url="https://gateway.example.test", api_token="test-token", feedback_capture_method="disabled")
    current = [config]
    monkeypatch.setattr(qt_bridge, "get_backend_config", lambda: current[0])
    monkeypatch.setattr(qt_bridge, "get_runtime_backend_config", lambda: current[0])
    value = qt_bridge.AuroraBridge(start_timer=False)
    value._test_config = current
    yield value
    value.close()


def test_mutations_run_single_flight_and_publish_only_on_gui_thread(bridge):
    owner = threading.get_ident()
    gate, started = threading.Event(), threading.Event()
    calls, ui_threads = [], []
    bridge.stateChanged.connect(lambda: ui_threads.append(threading.get_ident()))

    class Client:
        def create_correction(self, source, replacement, **kwargs):
            assert threading.get_ident() != owner
            calls.append(source)
            started.set()
            assert gate.wait(2)
        def list_corrections(self):
            assert threading.get_ident() != owner
            return []

    bridge._client_factory = lambda *args, **kwargs: Client()
    bridge.correction("add", {"source_phrase": "first", "replacement_phrase": "one"})
    assert started.wait(1)
    bridge.correction("add", {"source_phrase": "second", "replacement_phrase": "two"})
    assert calls == ["first"]
    assert bridge.state["correctionsBusy"]
    gate.set()
    spin_until(lambda: not bridge.state["correctionsBusy"])
    assert calls == ["first", "second"]
    assert ui_threads and set(ui_threads) == {owner}


def test_config_changes_discard_old_completions_and_queued_mutations(bridge):
    jobs = []
    bridge._run_job = lambda kind, generation, work, **kwargs: jobs.append((kind, generation, kwargs.get("epoch"), work))
    old = bridge._test_config[0]
    bridge.refreshCorrections()
    old_job = jobs[-1]
    bridge.correction("add", {"source_phrase": "first", "replacement_phrase": "one"})
    mutation = jobs[-1]
    bridge.correction("add", {"source_phrase": "second", "replacement_phrase": "two"})
    bridge._test_config[0] = replace(old, api_url="https://new.example.test")
    bridge._invalidate_config()
    bridge._test_config[0] = old
    bridge._invalidate_config()
    bridge._finish_job((*old_job[:3], (old, [{"id": "stale"}]), False))
    bridge._finish_job((*mutation[:3], None, False))
    assert bridge.state["corrections"] == []
    assert not bridge._mutation_queue and not bridge._mutation_running
    assert not bridge.state["correctionsBusy"]
    assert len(jobs) == 2


def test_closed_bridge_ignores_a_late_worker_completion(bridge):
    bridge.refreshCorrections = lambda: None
    before = bridge.state
    bridge.close()
    bridge._finish_job(("mutation", 0, bridge._config_epoch, None, True))
    assert bridge.state == before


def test_gateway_error_is_bounded_and_never_displays_or_logs_content(bridge, caplog):
    secret = "private-source private-replacement Bearer-test-token"
    class Client:
        def create_correction(self, *_args, **_kwargs):
            raise RuntimeError(secret)
        def list_corrections(self):
            return []
    bridge._client_factory = lambda *args, **kwargs: Client()
    bridge.correction("add", {"source_phrase": "private-source", "replacement_phrase": "private-replacement"})
    spin_until(lambda: not bridge.state["correctionsBusy"])
    message = bridge.state["correctionsStatus"]
    assert "failed" in message and len(message) < 180
    for private in secret.split():
        assert private not in repr(bridge.state)
        assert private not in caplog.text


def test_thread_start_failure_restores_retryable_state(bridge, monkeypatch):
    def fail_start(self):
        raise RuntimeError("private-source Bearer-test-token")
    monkeypatch.setattr(qt_bridge.threading.Thread, "start", fail_start)
    bridge.correction("add", {"source_phrase": "control speak", "replacement_phrase": "CtrlSpeak"})
    spin_until(lambda: not bridge.state["correctionsBusy"])
    assert not bridge._mutation_running
    assert "private-source" not in repr(bridge.state)
    assert len(bridge.state["correctionsStatus"]) < 180
