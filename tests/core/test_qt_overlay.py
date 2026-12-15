"""Real Qt capsule lifecycle plus truthful, monitor-bounded presentation."""
from dataclasses import replace
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from utils.qt_overlay import QtOverlay, overlay_rectangle, overlay_state, waveform_bar_levels
from utils.ui_state import TranscriptionUiSession, UiPhase

pytestmark = pytest.mark.core_headless


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication(["overlay-tests"])
    app.setQuitOnLastWindowClosed(False)
    return app


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("bounds", [(0, 0, 1920, 1040), (-1280, -80, 1280, 720), (0, 0, 320, 220), (0, 0, 1, 1)])
def test_capsule_stays_on_selected_workarea(bounds, live):
    left, top, width, height = bounds
    x, y, w, h = overlay_rectangle(*bounds, live=live)
    assert left <= x <= x + w <= left + width
    assert top <= y <= y + h <= top + height
    if height >= 720:
        assert (y < top + height / 2) is live


def test_waveform_uses_pcm_and_silence_is_flat():
    assert waveform_bar_levels([0] * 36) == (0.,) * 18
    assert waveform_bar_levels([], fallback=0.) == (0.,) * 18
    assert waveform_bar_levels([0, 0, .25, .25, 1, 1], count=3) == (0., .5, 1.)
    assert waveform_bar_levels([float("nan")], count=3) == (0.,) * 3


@pytest.mark.parametrize("state,phase", [({"muted": True, "editing": True}, "muted"), ({"editing": True}, "paused"), ({"finishing": True}, "finishing")])
def test_persistent_pause_has_priority_over_recent_phrase(state, phase):
    snapshot = replace(TranscriptionUiSession().snapshot(), phase=UiPhase.PROCESSING, level_fraction=.8)
    result = overlay_state(snapshot, dict(active=True, mode="live", processing=True, **state), samples=[.8] * 100)
    assert result["phase"] == phase
    assert result["listening"] is False
    assert result["bars"] == [0.] * 18 and result["level"] == 0.
    assert result["processing"] is (phase == "finishing")


def test_live_phrase_processing_keeps_real_listening_visual():
    snapshot = replace(TranscriptionUiSession().snapshot(), phase=UiPhase.PROCESSING)
    result = overlay_state(snapshot, {"active": True, "mode": "live", "processing": True}, samples=[.25] * 36)
    assert result["phase"] == "recording"
    assert result["listening"] and not result["processing"]
    assert "still listening" in result["detail"]
    assert result["bars"] == [.5] * 18


def test_real_window_never_reads_muted_pcm_or_accepts_focus(qt_app, monkeypatch):
    from utils import config_paths
    monkeypatch.setitem(config_paths.settings, "overlay_enabled", False)
    status = {"active": True, "mode": "live", "muted": True}
    snapshot = replace(TranscriptionUiSession().snapshot(), phase=UiPhase.PROCESSING)
    reads = []
    overlay = QtOverlay(qt_app, snapshot_provider=lambda: snapshot,
                        dictation_status_provider=lambda: status,
                        waveform_provider=lambda: reads.append(True) or [.25] * 36)
    try:
        overlay.show()
        QTest.qWait(70)
        assert overlay.is_open()
        assert not reads
        assert overlay.model.state["phase"] == "muted"
        for flag in (Qt.WindowDoesNotAcceptFocus, Qt.WindowTransparentForInput, Qt.FramelessWindowHint):
            assert overlay.window.flags() & flag
        assert overlay.window.rootObject() is not None
        assert not overlay.window.grabWindow().isNull()
        status["muted"] = False
        overlay.refresh()
        assert reads and overlay.model.state["listening"]
        live_position = overlay.window.position()
        status["active"] = False
        overlay.set_processing("unsafe diagnostic must not become copy")
        assert overlay.window.position() == live_position
        assert "unsafe diagnostic" not in repr(overlay.model.state)
        status["active"] = True
        overlay.hide(delay_ms=40)
        overlay.show()
        QTest.qWait(65)
        assert overlay.is_open()
        overlay.hide()
        assert not overlay.is_open()
        assert not overlay._timer.isActive() and not overlay._close_timer.isActive()
        status.update(active=False, mode="hold")
        overlay.show()
        assert not overlay.is_open()
    finally:
        overlay.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
