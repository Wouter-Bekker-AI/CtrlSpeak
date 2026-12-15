"""Updater/capture exclusion without audio, provider, or process operations."""
import threading
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.core_headless


def test_update_claim_blocks_actual_hold_and_retry_entry_points(monkeypatch):
    from utils import system
    monkeypatch.setattr(system, "_dictation_controller", None)
    monkeypatch.setattr(system, "_observe_pynput_press", lambda key: None)
    monkeypatch.setattr(system, "is_right_control", lambda key: True)
    touched = []
    monkeypatch.setattr(system, "_client_hotkey_available", lambda: touched.append("probe") or True)
    monkeypatch.setattr(system._failed_recording, "take", lambda factory: touched.append("retry"))
    previous = system._pending_dictation_start_generation
    assert system.begin_update_handoff()
    assert system._pending_dictation_start_generation > previous
    assert system.is_transcription_busy()
    assert not system.begin_update_handoff()
    system.on_press("Key.ctrl_r")
    assert system.retry_failed_recording() is False
    assert touched == []
    assert not system.recording
    system.end_update_handoff()
    assert not system.is_transcription_busy()


def test_active_recording_wins_before_update_claim(monkeypatch):
    from utils import system
    monkeypatch.setattr(system, "_dictation_controller", None)
    monkeypatch.setattr(system, "recording", True)
    assert system.begin_update_handoff() is False
    assert system._update_handoff_pending is False
    assert system.recording is True


def test_continuous_owner_wins_before_update_claim(monkeypatch):
    from utils import system
    owner = SimpleNamespace(lock=threading.RLock(), busy=lambda: True)
    monkeypatch.setattr(system, "_dictation_controller", owner)
    assert system.begin_update_handoff() is False
    assert system._update_handoff_pending is False


def test_claim_blocks_actual_continuous_start_method(monkeypatch):
    from utils import system
    from utils.dictation_integration import DesktopDictationController
    owner = SimpleNamespace(lock=threading.RLock(), busy=lambda: False, host=system,
                            _closed=False, resume_requested=threading.Event(), keyboard_fault=False)
    monkeypatch.setattr(system, "_dictation_controller", owner)
    assert system.begin_update_handoff()
    assert DesktopDictationController.start_mode(owner, "hands_free") is False
    assert DesktopDictationController.start_mode(owner, "live") is False
    system.end_update_handoff()


def test_update_claim_never_waits_for_key_callback_holding_owner_lock(monkeypatch):
    from utils import system
    owner = SimpleNamespace(lock=threading.RLock(), busy=lambda: False)
    monkeypatch.setattr(system, "_dictation_controller", owner)
    acquired, release = threading.Event(), threading.Event()
    def key_callback():
        with owner.lock:
            acquired.set()
            release.wait(2)
    worker = threading.Thread(target=key_callback)
    worker.start()
    assert acquired.wait(1)
    try:
        assert system.begin_update_handoff() is False
        assert system._update_handoff_pending is False
    finally:
        release.set()
        worker.join(1)
    assert system.begin_update_handoff()
    system.end_update_handoff()
