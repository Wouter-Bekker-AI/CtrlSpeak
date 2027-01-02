"""Headless unit tests for CommandPanel per-monitor smart dock, pre-focus capture, and dock-only prompt history."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

from types import SimpleNamespace
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtWidgets import QApplication

from utils.command_panel import CommandPanel

pytestmark = pytest.mark.core_headless


@pytest.fixture(scope="module")
def qt_app():
    QQuickStyle.setStyle("Basic")
    app = QApplication.instance() or QApplication(["command-panel-tests"])
    app.setQuitOnLastWindowClosed(False)
    return app


class _FakeScreen:
    def __init__(self, name: str, geom: QRect, avail: QRect | None = None, dpr: float = 1.0):
        self._name = name
        self._geom = geom
        self._avail = avail if avail is not None else geom
        self._dpr = dpr

    def name(self):
        return self._name

    def geometry(self):
        return self._geom

    def availableGeometry(self):
        return self._avail

    def devicePixelRatio(self):
        return self._dpr


def _base_fixture(**overrides):
    data = dict(
        number=1, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=30,
        handsFree=False, numbers=[], choices=[],
    )
    data.update(overrides)
    return data


def test_v0163_per_monitor_dock_anchors_prefer_cursor_and_compat_shim(qt_app, monkeypatch):
    s1 = _FakeScreen("DP-1", QRect(0, 0, 2560, 1440), QRect(0, 0, 2560, 1400))
    s2 = _FakeScreen("HDMI-1", QRect(2560, 0, 1920, 1080), QRect(2560, 0, 1920, 1040))
    cursor_state = {"pos": QPoint(400, 400)}

    monkeypatch.setattr(QGuiApplication, "screens", staticmethod(lambda: [s1, s2]))
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: s1))
    monkeypatch.setattr(
        QGuiApplication,
        "screenAt",
        staticmethod(lambda pt: s2 if pt.x() >= 2560 else s1),
    )
    monkeypatch.setattr(QCursor, "pos", staticmethod(lambda: cursor_state["pos"]))

    fixture = _base_fixture()
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None, key="f8", task_detail="", heard="",
    )
    panel = CommandPanel(commands)
    # Stub QWindow.setScreen so synthetic _FakeScreen objects don't require real QScreen pointers
    monkeypatch.setattr(panel.dock, "setScreen", lambda scr: None)
    try:
        panel.refresh()
        assert panel._dock_screen is s1
        assert panel._dock_anchor is None

        # 1. Drag dock on Monitor 1 -> stores anchor strictly under Monitor 1's key
        panel.drag_dock_to(80, 60, cursor_pos=QPoint(120, 90))
        m1_pos = (panel.dock.x(), panel.dock.y())
        assert panel._dock_anchor is not None and panel._dock_anchor[0] is s1
        assert panel._screen_key(s1) in panel._dock_anchors
        assert panel._screen_key(s2) not in panel._dock_anchors

        # 2. Move cursor to Monitor 2 and summon with prefer_cursor=True -> MUST appear on Monitor 2!
        cursor_state["pos"] = QPoint(3200, 500)
        panel._reposition_dock(prefer_cursor=True)
        assert panel._dock_screen is s2
        assert panel.dock.x() >= 2560  # Positioned inside Monitor 2 workarea, NOT dragged back to Monitor 1!

        # 3. Drag dock on Monitor 2 -> Monitor 2 gets its own independent saved anchor
        panel.drag_dock_to(2700, 90, cursor_pos=QPoint(2750, 120))
        m2_pos = (panel.dock.x(), panel.dock.y())
        assert panel._screen_key(s1) in panel._dock_anchors
        assert panel._screen_key(s2) in panel._dock_anchors
        assert m2_pos[0] >= 2560

        # 4. Move cursor back to Monitor 1 + prefer_cursor=True -> restores Monitor 1's saved anchor!
        cursor_state["pos"] = QPoint(500, 500)
        panel._reposition_dock(prefer_cursor=True)
        assert panel._dock_screen is s1
        assert (panel.dock.x(), panel.dock.y()) == m1_pos

        # 5. Resetting anchor on Monitor 1 pops ONLY Monitor 1 and preserves Monitor 2's anchor!
        panel._reset_dock_anchor()
        assert panel._screen_key(s1) not in panel._dock_anchors
        assert panel._screen_key(s2) in panel._dock_anchors
        assert (panel.dock.x(), panel.dock.y()) != m1_pos

        # 6. Moving cursor back to Monitor 2 STILL recalls Monitor 2's saved anchor!
        cursor_state["pos"] = QPoint(3200, 500)
        panel._reposition_dock(prefer_cursor=True)
        assert panel._dock_screen is s2
        assert (panel.dock.x(), panel.dock.y()) == m2_pos
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_v0163_panel_prepare_capture_passes_external_foreground_and_injects_dock_prompt_history(qt_app):
    external_fg = SimpleNamespace(hwnd=404, pid=os.getpid() + 1000, focus=1, app="Notepad")
    own_fg = SimpleNamespace(hwnd=505, pid=os.getpid(), focus=1, app="CtrlSpeak")
    fg_state = {"target": external_fg}
    prep_calls = []

    fixture = _base_fixture()
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture),
        prompt_history_state=lambda: {"promptHistory": ["Open Notepad", "Type hello"], "lastPrompt": "Type hello"},
        desktop=SimpleNamespace(foreground=lambda: fg_state["target"]),
        prepare_capture=lambda active_target=None: prep_calls.append(active_target) or True,
        approve=lambda _n: False,
        cancel=lambda: None,
        listen=lambda: None,
        configure=lambda *_a: None,
        key="f8",
        task_detail="",
        heard="",
    )
    panel = CommandPanel(commands)
    try:
        # 1. _prepare_capture captures external foreground window BEFORE dock focus steals it
        panel._prepare_capture()
        assert prep_calls == [external_fg]

        # 2. If foreground is CtrlSpeak itself, passes None instead of own PID
        fg_state["target"] = own_fg
        panel._prepare_capture()
        assert prep_calls == [external_fg, None]

        # 3. refresh() forwards dock-only promptHistory & lastPrompt to AssistantDock without touching snapshot()
        panel.refresh()
        raw_info = panel.dock.rootObject().property("info")
        dock_info = raw_info.toVariant() if hasattr(raw_info, "toVariant") else raw_info
        assert list(dock_info["promptHistory"]) == ["Open Notepad", "Type hello"]
        assert dock_info["lastPrompt"] == "Type hello"
        assert "promptHistory" not in commands.snapshot()
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_v0166_dock_stays_visible_during_review_and_never_overlaps_review_panel(qt_app, monkeypatch):
    from utils.command_panel import HIDE_DOCK_PHASES, _position_review_panel

    assert "review" not in HIDE_DOCK_PHASES
    assert "verify" not in HIDE_DOCK_PHASES
    assert "choose" not in HIDE_DOCK_PHASES

    # Pure non-overlap geometry check across typical monitor sizes
    area = QRect(0, 0, 1920, 1040)
    dock_geo = QRect(616, 948, 688, 76)
    px, py = _position_review_panel(area, 430, 248, QRect(), dock_geo)
    assert not QRect(px, py, 430, 248).intersects(dock_geo)

    fixture = _base_fixture(phase="idle", visible=False)
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None, key="f8", task_detail="", heard="",
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        assert panel.dock.isVisible()

        # Review phase MUST keep Agent Bar visible AND position review card without colliding with dock
        fixture.update(
            phase="review", visible=True, runningTask=True,
            title="Review task step", message="Click · Send", seconds=20, number=12,
        )
        panel.refresh()
        assert panel.dock.isVisible()
        assert panel.panel.isVisible()
        assert not panel.panel.geometry().intersects(panel.dock.geometry())

        # Aiming hides dock briefly, then result & listening MUST restore dock cleanly
        fixture.update(phase="aiming", visible=True)
        panel.refresh()
        assert not panel.dock.isVisible()

        fixture.update(phase="result", visible=True, runningTask=False, message="Done")
        panel.refresh()
        assert panel.dock.isVisible()
        assert not panel.panel.isVisible()

        fixture.update(phase="listening", visible=True, handsFree=True, message="Listening")
        panel.refresh()
        assert panel.dock.isVisible()
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_v0166_ensure_command_panel_auto_shows_dock_when_assistant_enabled(qt_app):
    from PySide6.QtCore import Qt
    from utils import qt_gui

    fixture = _base_fixture(phase="listening", visible=True, handsFree=True)
    commands = SimpleNamespace(
        enabled=False,
        assistant=SimpleNamespace(enabled=True),
        snapshot=lambda: dict(fixture),
        approve=lambda _n: False,
        cancel=lambda: None,
        listen=lambda: None,
        configure=lambda *_a: None,
        key="f8",
        task_detail="",
        heard="",
    )
    orig_panel = qt_gui._command_panel
    qt_gui._command_panel = None
    try:
        assert qt_gui._ensure_command_panel(commands) is True
        assert qt_gui._command_panel is not None
        assert qt_gui._command_panel.dock.isVisible()
        assert qt_gui._command_panel.dock.flags() & Qt.WindowDoesNotAcceptFocus
    finally:
        if qt_gui._command_panel is not None:
            qt_gui._command_panel.dispose()
        qt_gui._command_panel = orig_panel
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_v0167_pointer_arrow_tracks_every_event_seq_and_forwards_queued_prompts(qt_app):
    from PySide6.QtCore import QMetaObject
    from PySide6.QtQuick import QQuickItem

    cleared = []
    queued = ["Open Spotify and play jazz", "Check calendar"]
    fixture = _base_fixture(
        phase="checking", visible=True, runningTask=True, handsFree=True,
        title="Task · Step 2", message="Clicking button",
        pointerTarget=[320, 240], pointerKind="click", pointerEventSeq=1,
    )
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture),
        queue_state=lambda: {"queuedPrompts": list(queued)},
        clear_queue=lambda: (cleared.append(True), queued.clear()),
        approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None,
        key="f8", task_detail="", heard="",
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        assert panel.pointer.isVisible()
        ptr_root = panel.pointer.rootObject()
        assert ptr_root.property("kind") == "click"
        assert ptr_root.property("landed") is True
        assert ptr_root.property("eventSeq") == 1
        assert ptr_root.findChild(QQuickItem, "cursorArrowCanvas") is not None
        assert panel.ripple.isActive()

        # Second pointer event (e.g. rightclick in a batch) repositions & updates kind cleanly
        fixture.update(pointerTarget=[410, 310], pointerKind="rightclick", pointerEventSeq=2)
        panel.refresh()
        assert panel.pointer.isVisible()
        assert ptr_root.property("kind") == "rightclick"
        assert ptr_root.property("eventSeq") == 2

        # Dock shows live-listening-while-working strip + queued prompts chip & Clear button
        dock_root = panel.dock.rootObject()
        assert dock_root.findChild(QQuickItem, "dockListeningWhileWorkingRow").isVisible()
        q_card = dock_root.findChild(QQuickItem, "dockQueuedPromptsCard")
        q_text = dock_root.findChild(QQuickItem, "dockQueuedPromptsText")
        q_clear = dock_root.findChild(QQuickItem, "dockClearQueueButton")
        assert q_card is not None and q_card.isVisible()
        assert "Open Spotify" in q_text.property("text")
        assert QMetaObject.invokeMethod(q_clear, "click")
        assert cleared == [True]
        assert not q_card.isVisible()
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
