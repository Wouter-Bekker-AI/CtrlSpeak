"""Windows wake recovery contract; fake hooks, no input, audio or service calls."""
from types import SimpleNamespace

import pytest

from utils import dictation_integration as integration, system
from utils.dictation_runtime import DictationSession

pytestmark = pytest.mark.core_headless


class Hook:
    def __init__(self, **callbacks):
        self.callbacks = callbacks
        self.alive = self.stuck = False
        self.joins = []

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def stop(self):
        pass

    def join(self, timeout):
        assert 0 < timeout <= 2
        self.joins.append(timeout)
        if not self.stuck:
            self.alive = False


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(integration.sys, "platform", "win32")
    monkeypatch.setattr(system, "settings", {})
    monkeypatch.setattr(system, "client_enabled", True)
    monkeypatch.setattr(system, "recording", False)
    monkeypatch.setattr(system, "_feedback_modifiers", {"ctrl", "shift"})
    monkeypatch.setattr(system, "_feedback_coordinator", None)
    monkeypatch.setattr(system, "_hold_gesture_tentative", False)
    notices, observed = [], []
    monkeypatch.setattr(system, "notify", notices.append)
    monkeypatch.setattr(system, "_observe_pynput_press", lambda k: observed.append(("press", k)))
    monkeypatch.setattr(system, "_observe_pynput_release", lambda k: observed.append(("release", k)))
    monkeypatch.setattr(system, "on_press", lambda k: pytest.fail("unexpected microphone start"))
    monkeypatch.setattr(system, "on_release", lambda k: pytest.fail("unexpected transcription"))
    monkeypatch.setattr(system, "create_global_listener", Hook)
    monkeypatch.setattr(integration, "held_windows_shortcuts", lambda *keys: set())
    monkeypatch.setattr(integration, "windows_hook_installed", lambda hook, _stop: hook.is_alive())
    c = integration.DesktopDictationController(system)
    monkeypatch.setattr(system, "_dictation_controller", c)
    c._changed = lambda: None
    old = system._new_keyboard_observer(c)
    old.start()
    monkeypatch.setattr(system, "listener", old)
    old_mouse = Hook()
    old_mouse.start()
    c.mouse, c.mouse_ready = old_mouse, True
    def new_mouse():
        assert not old_mouse.is_alive()
        c.mouse = Hook()
        c.mouse.start()
        c.mouse_ready = True
    c._start_mouse = new_mouse
    return SimpleNamespace(owner=c, old=old, mouse=old_mouse, notices=notices, observed=observed)


def repair(client):
    system.request_windows_listener_recovery()
    system.request_windows_listener_recovery()
    assert client.owner.resume_requested.is_set()
    assert not client.old.joins  # native callback does not stop, join or start hooks
    client.owner._recover_windows_observers()


@pytest.mark.parametrize("mode", ["live", "hands_free"])
def test_resume_preserves_continuous_owner_but_requires_fresh_edges(client, mode):
    c, old = client.owner, client.old
    session = DictationSession(mode, capture=None, transcribe=None, deliver=None, target=lambda: 1)
    c.session = session
    old.callbacks["on_press"]("ctrl_r")  # Release lost while asleep.
    assert session.keys_held
    session.pending.append("held before wake")
    c.pending_start = ("live", 42)
    repair(client)
    assert c.session is session and session.muted and not session.keys_held
    assert not session.cancel.is_set() and not session.finishing
    assert session.pending == ["held before wake"]
    assert not c.gestures.keys_down and c.pending_start is None and not system._feedback_modifiers
    assert old.joins and client.mouse.joins and system.listener is not old
    assert c.mouse_ready and c.mouse is not client.mouse and not c.keyboard_fault
    old.callbacks["on_press"]("ctrl_r")
    old.callbacks["on_release"]("ctrl_r")
    assert not session.finishing and client.observed == [("press", "ctrl_r")]
    system.listener.callbacks["on_release"]("ctrl_r")
    assert not session.finishing
    system.listener.callbacks["on_press"]("ctrl_r")
    system.listener.callbacks["on_release"]("ctrl_r")
    assert session.finishing and session.stop_capture.is_set()


def test_stuck_old_hook_never_gets_a_second_owner(client):
    client.old.stuck = True
    repair(client)
    assert system.listener is client.old and client.owner.keyboard_fault and client.notices
    client.old.callbacks["on_press"]("ctrl_r")
    assert not client.observed


def test_async_hook_install_failure_is_visible_and_leaves_shortcuts_blocked(client, monkeypatch):
    monkeypatch.setattr(integration, "windows_hook_installed", lambda *_: False)
    repair(client)
    assert client.owner.keyboard_fault and client.notices and not client.owner.mouse_ready
    assert not client.old.is_alive()
    assert not system.listener.is_alive()  # Failed installation must not leak a hook thread.
    system.listener.callbacks["on_press"]("ctrl_r")
    assert not client.observed


def test_stop_during_retirement_does_not_resurrect(client, monkeypatch):
    def join(timeout):
        client.old.alive = False
        monkeypatch.setattr(system, "client_enabled", False)
        client.owner.stop.set()
    client.old.join = join
    repair(client)
    assert system.listener is client.old and client.owner.mouse is client.mouse
    assert not client.owner.resume_requested.is_set() and not client.notices
    system.request_windows_listener_recovery()
    assert not client.owner.resume_requested.is_set()


def test_interrupted_hold_is_cancelled_not_submitted(client, monkeypatch):
    c = client.owner
    c.hold_committed = True
    monkeypatch.setattr(system, "recording", True)
    calls = []
    monkeypatch.setattr(system, "cancel_active_transcription", lambda: calls.append("cancel"))
    monkeypatch.setattr(integration, "held_windows_shortcuts", lambda *keys: {"ctrl_r"})
    repair(client)
    assert calls == ["cancel"] and not c.hold_committed and not c.provisional
    system.listener.callbacks["on_press"]("ctrl_r")  # Hardware repeat.
    system.listener.callbacks["on_release"]("ctrl_r")
    assert not c.gestures.keys_down and not client.observed
    assert not c._await_release
