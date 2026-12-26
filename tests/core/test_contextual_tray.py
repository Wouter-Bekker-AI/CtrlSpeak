"""The native menu must tell the truth even when no CtrlSpeak window is open."""
import os
from types import SimpleNamespace
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

import pytest

from utils import system

pytestmark = pytest.mark.core_headless


class _Menu(list):
    SEPARATOR = object()

    def __init__(self, *items):
        super().__init__(items)

    def current(self):
        def read(value):
            return value(None) if callable(value) else value
        return {read(row.label): (read(row.enabled), row.default) for row in self
                if row is not self.SEPARATOR and read(row.visible)}


def _item(label, action, *, enabled=True, visible=True, default=False):
    return SimpleNamespace(label=label, action=action, enabled=enabled, visible=visible, default=default)


def test_native_menu_changes_with_session_not_with_window_visibility(monkeypatch):
    data = {}
    monkeypatch.setattr(system, "client_enabled", True)
    monkeypatch.setattr(system, "transcription_ui_session", SimpleNamespace(phase=system.UiPhase.IDLE))
    monkeypatch.setattr(system, "get_dictation_status", lambda: data)
    monkeypatch.setattr(system, "is_transcription_busy", lambda _item=None: bool(data.get("active")))
    monkeypatch.setattr(system, "has_failed_recording", lambda _item=None: bool(data.get("failed")))
    monkeypatch.setattr(system, "has_last_transcript", lambda _item=None: False)
    menu = system._build_native_tray_menu(SimpleNamespace(Menu=_Menu, MenuItem=_item))

    idle = menu.current()
    assert idle[f"CtrlSpeak {system.APP_VERSION} · Ready"] == (False, False)
    assert idle["Show / hide quick panel"] == (True, True)
    assert idle["Commands"] == (True, False)
    assert idle["Key Phrases"] == (True, False)
    assert ("Ask CtrlSpeak" in idle) == sys.platform.startswith("win")
    assert idle["Submit correction…"] == idle["Check for updates"] == (True, False)
    assert idle["Copy last transcript"] == (False, False)
    assert "Start hands-free (3 seconds)" in idle
    assert ("Start live dictation (3 seconds)" in idle) == sys.platform.startswith("win")
    assert "Finish dictation" not in idle and "Cancel active transcription" not in idle
    assert "Retry failed recording…" not in idle and "Discard pending text" not in idle

    data.update(active=True, mode="live", muted=True)
    active = menu.current()
    assert active[f"CtrlSpeak {system.APP_VERSION} · Live · Muted"] == (False, False)
    assert active["Finish dictation"] == active["Unmute dictation"] == (True, False)
    assert "Start hands-free (3 seconds)" not in active and "Cancel active transcription" in active
    data["finishing"] = True
    assert menu.current()["Finish dictation"] == (False, False)

    data.update(active=False, failed=True, pending_count=2)
    recovered = menu.current()
    assert f"CtrlSpeak {system.APP_VERSION} · Text waiting" in recovered
    assert "Copy pending text" in recovered and "Discard pending text" in recovered
    assert "Retry failed recording…" in recovered and "Discard failed recording" in recovered
    assert recovered["Start hands-free (3 seconds)"] == (False, False)


def test_native_update_action_queues_updates_page(monkeypatch):
    icon, open_updates, queued = object(), object(), []
    monkeypatch.setitem(sys.modules, "utils.gui", SimpleNamespace(_open_and_check_updates=open_updates))
    monkeypatch.setattr(system, "enqueue_management_task", lambda *args: queued.append(args))
    system.check_for_updates_from_tray(icon, None)
    assert queued == [(open_updates, icon)]


@pytest.mark.parametrize("consent", [False, True])
def test_native_live_start_respects_consent_and_destination_grace(monkeypatch, consent):
    import utils
    closed, timers, notifications = [], [], []
    root = SimpleNamespace(after=lambda delay, fn: timers.append((delay, fn)))
    def panel(name):
        return SimpleNamespace(window=name, close=lambda: closed.append(name), is_open=lambda: True)
    gui = SimpleNamespace(tk_root=root, ensure_management_ui_thread=lambda: None,
                          tray_flyout=panel("flyout"), management_window=panel("centre"))
    monkeypatch.setattr(utils, "gui", gui, raising=False)
    asked = []
    def confirm(parent):
        asked.append(parent)
        return consent
    gui.confirm_live_dictation = confirm
    monkeypatch.setitem(sys.modules, "utils.gui", gui)
    monkeypatch.setattr(system, "enqueue_management_task", lambda fn: fn())
    monkeypatch.setattr(system, "notify", lambda msg, **kw: notifications.append(msg))
    started = []
    monkeypatch.setattr(system, "start_dictation_mode", started.append)
    system._start_mode_from_tray("live")
    assert asked == ["flyout"]
    assert closed == (["flyout", "centre"] if consent else [])
    assert bool(notifications) is consent
    assert [delay for delay, fn in timers] == ([3000] if consent else [])
    assert not started
    if consent:
        timers[0][1]()
        assert started == ["live"]


@pytest.fixture
def delayed_start(monkeypatch):
    import utils
    scheduled, timers, started = [], [], []
    gui = SimpleNamespace(
        tk_root=SimpleNamespace(after=lambda delay, callback: timers.append((delay, callback))),
        ensure_management_ui_thread=lambda: None, tray_flyout=None, management_window=None,
        confirm_live_dictation=lambda _parent: True, request_management_ui_shutdown=lambda: None,
    )
    monkeypatch.setattr(utils, "gui", gui, raising=False)
    monkeypatch.setitem(sys.modules, "utils.gui", gui)
    monkeypatch.setattr(system, "enqueue_management_task", scheduled.append)
    monkeypatch.setattr(system, "notify", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(system, "start_dictation_mode", started.append)
    return SimpleNamespace(gui=gui, scheduled=scheduled, timers=timers, started=started)


def test_newer_start_replaces_queued_request_before_any_timer_is_created(delayed_start):
    system._start_mode_from_tray("hands_free")
    system._start_mode_from_tray("live")
    for callback in delayed_start.scheduled:
        callback()
    assert len(delayed_start.timers) == 1
    delay, callback = delayed_start.timers[0]
    assert delay == 3000
    callback()
    callback()  # A stale or repeated delivery cannot start a second session.
    assert delayed_start.started == ["live"]


def test_newer_start_invalidates_an_already_scheduled_focus_grace(delayed_start):
    system._start_mode_from_tray("hands_free")
    delayed_start.scheduled.pop()()
    system._start_mode_from_tray("live")
    delayed_start.scheduled.pop()()
    assert [delay for delay, _ in delayed_start.timers] == [3000, 3000]
    for _, callback in delayed_start.timers:
        callback()
    assert delayed_start.started == ["live"]


@pytest.mark.parametrize("action", ["cancel_active_transcription", "finish_dictation_mode", "stop_client_listener", "shutdown_all"])
@pytest.mark.parametrize("timer_created", [False, True])
def test_cancel_finish_stop_and_shutdown_revoke_pending_start(delayed_start, monkeypatch, action, timer_created):
    monkeypatch.setattr(system, "_dictation_controller", SimpleNamespace(cancel=lambda: True, busy=lambda: False))
    monkeypatch.setattr(system, "_stop_client_and_release_workers", lambda: None)
    monkeypatch.setattr(system, "shutdown_server", lambda: None)
    monkeypatch.setattr(system, "stop_discovery_listener", lambda: None)
    system._start_mode_from_tray("hands_free")
    if timer_created:
        delayed_start.scheduled.pop()()
    getattr(system, action)()
    for callback in delayed_start.scheduled:
        callback()
    for _, callback in delayed_start.timers:
        callback()
    assert delayed_start.started == []


def test_denied_new_live_request_does_not_revive_previous_start(delayed_start):
    system._start_mode_from_tray("hands_free")
    delayed_start.scheduled.pop()()
    delayed_start.gui.confirm_live_dictation = lambda _parent: False
    system._start_mode_from_tray("live")
    delayed_start.scheduled.pop()()
    assert len(delayed_start.timers) == 1
    delayed_start.timers[0][1]()
    assert delayed_start.started == []


def test_tray_panel_and_qt_gui_expose_ask_ctrlspeak_and_commands_actions(monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent, QMetaObject
    from PySide6.QtQuick import QQuickItem
    from PySide6.QtQuickControls2 import QQuickStyle
    from PySide6.QtWidgets import QApplication
    from utils import qt_bridge, qt_gui

    QQuickStyle.setStyle("Basic")
    app = QApplication.instance() or QApplication(["tray-panel-test"])
    app.setQuitOnLastWindowClosed(False)
    bridge = qt_bridge.AuroraBridge(offline=True, start_timer=False)
    bridge._publish(
        commandsSupported=True,
        clientEnabled=True,
        agentBarHotkey="ctrl+space",
        commands={"enabled": False, "assistant": False, "busy": False},
    )
    actions = []
    bridge.requestAction.connect(actions.append)

    flyout = qt_gui.QtTrayFlyout(bridge=bridge)
    try:
        root = flyout.window.rootObject()
        ask_btn = root.findChild(QQuickItem, "askCtrlSpeakButton")
        cmd_btn = root.findChild(QQuickItem, "openCommandsButton")
        kp_toggle = root.findChild(QQuickItem, "trayKeyPhrasesToggle")
        kp_btn = root.findChild(QQuickItem, "openKeyPhrasesButton")
        assert ask_btn is not None and ask_btn.isEnabled()
        assert cmd_btn is not None and cmd_btn.isEnabled()
        assert kp_toggle is not None
        assert kp_btn is not None and kp_btn.isEnabled()
        assert root.findChild(QQuickItem, "openCaptureButton") is not None
        assert root.findChild(QQuickItem, "openRoutingButton") is not None
        assert root.findChild(QQuickItem, "openCorrectionsButton") is not None
        assert root.findChild(QQuickItem, "openUpdatesButton") is not None
        assert QMetaObject.invokeMethod(cmd_btn, "click")
        assert QMetaObject.invokeMethod(kp_btn, "click")
        assert "openCommands" in actions
        assert "openKeyPhrases" in actions
    finally:
        flyout.dispose()
        bridge.close()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()

    # Verify qt_gui._open_agent_bar, _open_commands_page, _open_key_phrases_page,
    # and _handle_key_phrase_action route cleanly without touching the live desktop.
    opened_pages = []
    monkeypatch.setattr(qt_gui, "_show_management_page", lambda icon, page: opened_pages.append((icon, page)))
    qt_gui._open_commands_page("tray-icon")
    qt_gui._open_key_phrases_page("tray-icon")
    assert opened_pages == [("tray-icon", "Commands"), ("tray-icon", "Key Phrases")]

    activated = []
    fake_flyout = SimpleNamespace(close=lambda: activated.append("closed_flyout"))
    monkeypatch.setattr(qt_gui, "tray_flyout", fake_flyout)
    monkeypatch.setattr(qt_gui, "management_window", None)
    monkeypatch.setattr(qt_gui, "_activate_agent_bar", lambda br: activated.append(("activate", br)) or True)
    assert qt_gui._open_agent_bar("tray-icon") is True
    assert activated == ["closed_flyout", ("activate", None)]

    # Test built-in internal action dispatch cleanly with mocked runtime objects.
    dispatched = []
    fake_commands = SimpleNamespace(
        assistant=SimpleNamespace(enabled=True),
        listen=lambda: dispatched.append("listen"),
        cancel=lambda: dispatched.append("cancel"),
    )
    fake_panel = SimpleNamespace(refresh=lambda: dispatched.append("refresh"))
    monkeypatch.setattr(qt_gui, "_command_panel", fake_panel)
    monkeypatch.setattr(system, "commands", fake_commands)
    monkeypatch.setattr(system, "_dictation_controller", SimpleNamespace(busy=lambda: False))
    monkeypatch.setattr(system, "start_dictation_mode", lambda mode: dispatched.append(("start", mode)) or True)
    monkeypatch.setattr(system, "finish_dictation_mode", lambda: dispatched.append("finish"))

    assert qt_gui._handle_key_phrase_action("action:agent_bar") is True
    assert qt_gui._handle_key_phrase_action("action:agent_listen") is True
    assert qt_gui._handle_key_phrase_action("action:stop_agent") is True
    assert qt_gui._handle_key_phrase_action("action:toggle_hands_free") is True
    monkeypatch.setattr(system, "_dictation_controller", SimpleNamespace(busy=lambda: True))
    assert qt_gui._handle_key_phrase_action("action:toggle_hands_free") is True
    assert qt_gui._handle_key_phrase_action("action:unknown") is False
    assert "listen" in dispatched and "cancel" in dispatched
    assert ("start", "hands_free") in dispatched and "finish" in dispatched
