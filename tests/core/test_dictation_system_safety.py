"""System integration with fake clipboard and cancellation, never OS input."""
import threading
from types import SimpleNamespace

import pytest

from utils.dictation_runtime import DictationSession

pytestmark = pytest.mark.core_headless


def test_copy_pending_only_acknowledges_the_clipboard_snapshot(monkeypatch):
    from utils import system
    session = DictationSession("live", capture=lambda *a: None,
                               transcribe=lambda *a: None, deliver=lambda *a: None,
                               target=lambda: 1)
    session._hold_result("copied phrase")
    monkeypatch.setattr(system, "_dictation_controller", SimpleNamespace(session=session))
    copied = []

    def copy(text):
        copied.append(text)
        session._hold_result("arrived during copy")
        return True

    monkeypatch.setattr(system, "copy_to_clipboard", copy)
    assert system.copy_pending_dictation()
    assert copied == ["copied phrase"]
    assert session.pending_text() == "arrived during copy"


def test_copy_failure_preserves_held_text(monkeypatch):
    from utils import system
    session = DictationSession("live", capture=lambda *a: None,
                               transcribe=lambda *a: None, deliver=lambda *a: None,
                               target=lambda: 1)
    session._hold_result("keep me")
    monkeypatch.setattr(system, "_dictation_controller", SimpleNamespace(session=session))
    monkeypatch.setattr(system, "copy_to_clipboard", lambda text: False)
    assert not system.copy_pending_dictation()
    assert session.pending_text() == "keep me"


def test_shutdown_wait_does_not_forget_continuous_owner(monkeypatch):
    from utils import system
    done = threading.Event()
    monkeypatch.setattr(system, "_dictation_controller", SimpleNamespace(session=SimpleNamespace(done=done)))
    monkeypatch.setattr(system, "cancel_active_transcription", lambda: True)
    monkeypatch.setattr(system, "_clear_waveform_buffers", lambda: None)
    for name in ("recording_thread", "transcription_thread", "recording_file_path"):
        monkeypatch.setattr(system, name, None)
    assert not system.cancel_and_wait_for_active_transcription(0)
    done.set()
    assert system.cancel_and_wait_for_active_transcription(0)


def test_listener_restart_refuses_unreleased_previous_controller(monkeypatch):
    from utils import system
    monkeypatch.setattr(system, "listener", None)
    previous = SimpleNamespace(shutdown=lambda **kwargs: False)
    monkeypatch.setattr(system, "_dictation_controller", previous)
    messages = []
    monkeypatch.setattr(system, "notify", messages.append)
    system.start_client_listener()
    assert system._dictation_controller is previous
    assert system.listener is None
    assert messages


def test_dictation_key_phrase_interception_respects_isolation_live_mode_and_toggle(monkeypatch):
    from utils import key_phrases as kp
    from utils import system
    from utils.transcription_backend import TranscriptionResult

    typed = []
    audited = []
    feedback_tracked = []
    injected_targets = []
    cues = []

    monkeypatch.setattr(system, "insert_text_into_focus", lambda text, **kw: typed.append(text))
    monkeypatch.setattr(system, "record_injection", lambda result, text, **kw: audited.append((text, kw.get("outcome"))))
    monkeypatch.setattr(system, "track_feedback_injection", lambda res: feedback_tracked.append(res.text))
    monkeypatch.setattr(system, "play_ui_cue", lambda kind, **kw: cues.append(kind) or True)
    monkeypatch.setattr(
        kp,
        "inject_target",
        lambda target, **kw: injected_targets.append(target) or kp.InjectionResult(True, "injected", target, "hotkey"),
    )

    with system.settings_lock:
        system.settings["key_phrases_in_dictation"] = True
        system.settings["key_phrases_match_mode"] = "balanced"
        system.settings["key_phrases_feedback"] = "tick"
        system.settings["key_phrases"] = kp.default_key_phrases()

    # 1. Isolated Hold-Ctrl / Hands-Free dictation intercepts "Copy this" and "Scroll down"
    system.inject_transcription_result(TranscriptionResult(text="Copy this", metadata={}))
    system.inject_transcription_result(TranscriptionResult(text="Scroll down.", metadata={}))
    assert injected_targets == ["ctrl+c", "action:scroll_down"]
    assert typed == []
    assert feedback_tracked == []
    assert any(outcome == "key_phrase_hotkey" for _, outcome in audited)
    assert len(cues) == 2

    # 2. Embedded phrase in a longer sentence is NEVER intercepted -> typed normally
    system.inject_transcription_result(TranscriptionResult(text="Please copy this paragraph for me.", metadata={}))
    assert typed == ["Please copy this paragraph for me."]
    assert len(injected_targets) == 2

    # 3. Live Dictation chunks are NEVER intercepted -> typed normally
    system.inject_transcription_result(TranscriptionResult(text="Copy this", metadata={"live_chunk": True}))
    assert typed[-1] == "Copy this "
    assert len(injected_targets) == 2

    # 4. Disabling key_phrases_in_dictation types normally
    with system.settings_lock:
        system.settings["key_phrases_in_dictation"] = False
    system.inject_transcription_result(TranscriptionResult(text="Copy this", metadata={}))
    assert typed[-1] == "Copy this"
    assert len(injected_targets) == 2


def test_capture_pending_synchronously_yields_passive_listener(monkeypatch):
    from utils import system

    yielded = []
    fake_passive = SimpleNamespace(
        notify_yield=lambda: yielded.append(True),
        is_holding_pyaudio=lambda: False,
        wait_until_released=lambda timeout=0.1: True,
        suppress_for=lambda seconds=0.4: None,
    )
    monkeypatch.setattr(system, "_passive_listener", fake_passive)
    try:
        system._set_pyaudio_capture_pending(True)
        assert system._pyaudio_capture_pending.is_set()
        assert system._passive_yield_event.is_set()
        assert yielded == [True]
    finally:
        system._set_pyaudio_capture_pending(False)
    assert not system._pyaudio_capture_pending.is_set()
    assert not system._passive_yield_event.is_set()
