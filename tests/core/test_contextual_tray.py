"""The native menu must tell the truth even when no CtrlSpeak window is open."""
from types import SimpleNamespace
import sys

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
    monkeypatch.setitem(sys.modules, "utils.midnight_signal_ui", SimpleNamespace(confirm_live_dictation=confirm))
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
