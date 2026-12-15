"""Native Qt window ownership: closing surfaces never stops dictation/runtime."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import pytest
from PySide6.QtCore import QObject, Qt
from PySide6.QtTest import QTest

from utils import gui

pytestmark = pytest.mark.core_headless


@pytest.fixture
def surfaces(monkeypatch):
    from utils import system
    quit_calls, cancel_calls = [], []
    monkeypatch.setattr(system, "shutdown_all", lambda: quit_calls.append(True))
    monkeypatch.setattr(system, "cancel_active_transcription", lambda: cancel_calls.append(True))
    manager = gui.ManagementWindow(offline=True)
    flyout = gui.QtTrayFlyout(bridge=manager.bridge)
    monkeypatch.setattr(gui, "management_window", manager)
    monkeypatch.setattr(gui, "tray_flyout", flyout)
    QTest.qWait(30)
    yield manager, flyout, quit_calls, cancel_calls
    flyout.dispose()
    manager.dispose()
    gui.application.processEvents()


@pytest.mark.parametrize("page", ["Capture", "Routing", "Corrections", "Updates"])
def test_quick_links_hide_panel_before_opening_named_destination(surfaces, page):
    manager, flyout, quit_calls, cancel_calls = surfaces
    flyout.toggle()
    button = flyout.window.rootObject().findChild(QObject, "open" + page + "Button")
    assert button is not None
    observed = []
    original = manager.bring_to_front
    manager.bring_to_front = lambda: (observed.append((manager.window.property("currentPage"), flyout.is_open())), original())
    button.clicked.emit()
    QTest.qWait(20)
    assert observed == [(page, False)]
    assert manager.is_open() and not flyout.is_open()
    assert not quit_calls and not cancel_calls


def test_hide_escape_close_and_toggle_reuse_window_without_stopping_bridge(surfaces):
    manager, flyout, quit_calls, cancel_calls = surfaces
    first_window = flyout.window
    flyout.toggle()
    hide = first_window.rootObject().findChild(QObject, "hidePanelButton")
    assert hide is not None and hide.property("text") == "Hide"
    hide.clicked.emit()
    assert not flyout.is_open()
    flyout.toggle()
    QTest.keyClick(first_window, Qt.Key_Escape)
    QTest.qWait(20)
    assert not flyout.is_open()
    flyout.toggle()
    first_window.close()
    assert not flyout.is_open()
    flyout.toggle()
    flyout.toggle()
    assert not flyout.is_open()
    assert flyout.window is first_window
    assert not manager.bridge._closed
    assert manager.bridge._timer.isActive()
    assert not quit_calls and not cancel_calls


def test_management_close_is_hide_and_next_open_reuses_controller(surfaces):
    manager, flyout, quit_calls, cancel_calls = surfaces
    bridge, window = manager.bridge, manager.window
    window.close()
    assert not manager.is_open()
    assert not bridge._closed
    gui._show_management_page(None, "Corrections")
    assert gui.management_window is manager and manager.window is window
    assert manager.window.property("currentPage") == "Corrections"
    assert manager.is_open()
    assert not quit_calls and not cancel_calls


def test_disposing_flyout_preserves_shared_bridge_until_owner_disposes(surfaces):
    manager, flyout, quit_calls, cancel_calls = surfaces
    flyout.toggle()
    flyout.dispose()
    flyout.dispose()
    assert not manager.bridge._closed
    manager.dispose()
    manager.dispose()
    assert manager.bridge._closed
    assert not manager.bridge._timer.isActive()
    assert not quit_calls and not cancel_calls


def test_real_qml_surfaces_render_without_capture_or_network(surfaces):
    manager, flyout, _, _ = surfaces
    flyout.toggle()
    QTest.qWait(50)
    assert not manager.window.grabWindow().isNull()
    assert not flyout.window.grabWindow().isNull()
    assert manager.bridge.state["phase"] == "idle"
    assert manager.bridge.state["micLevel"] == 0
