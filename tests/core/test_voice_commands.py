"""No microphone, user input, credentials or network services."""
from __future__ import annotations
from types import SimpleNamespace
import threading

import pytest

from utils import command_desktop as desktop, command_intents as speech, voice_commands as voice
from utils.dictation_integration import DesktopDictationController
from utils.transcription_backend import BackendConfig

pytestmark = pytest.mark.core_headless

GOOD = {
    "scroll down": "scroll down", "scroll up": "scroll up", "next tab": "next tab",
    "previous tab": "previous tab", "zoom in": "zoom in", "zoom out": "zoom out",
    "scroll down a bit": "scroll down", "scroll up a little": "scroll up",
    "switch to the next tab": "next tab", "go to the previous tab": "previous tab",
}
BAD = ["do not scroll down", "don't zoom in", "next tab and close", "never zoom out", "next tab or previous tab",
       "type next tab", "say zoom in", "this is a test", "open a new tab", "zoom in then scroll down"]


def test_50_short_utterances_and_50_near_misses():
    for prefix in ("", "Please ", "Could you ", "Would you please ", "Can you "):
        for phrase, action in GOOD.items():
            assert speech.parse(prefix + phrase + ".") == speech.Intent(action)
        for phrase in BAD:
            assert speech.parse(prefix + phrase + "?") is None
    assert speech.parse("scroll up\nnext tab") is None
    assert speech.parse("point to the Search") == speech.Intent("highlight", "search")
    assert speech.parse("highlight Search then click") is None


def test_gpu_route_passes_no_paid_key_and_keeps_raw_words(monkeypatch, tmp_path):
    cfg = BackendConfig("api", "https://offline.invalid", None, "disabled",
                        provider_strategy="ubuntu-gpu-preferred", gpu_cleanup_enabled=True)
    seen = []
    class Client:
        def __init__(self, scoped, **kw):
            seen.append(scoped)
            assert kw["openai_api_key"] == ""
        def transcribe(self, path):
            return SimpleNamespace(raw_text="do not scroll down", text="scroll down",
                                   metadata={"provider_used": "ubuntu-gpu-large-v3-turbo"})
    monkeypatch.setattr(speech, "get_runtime_backend_config", lambda: cfg)
    monkeypatch.setattr(speech, "ApiTranscriptionClient", Client)
    words, provider = speech.recognize(tmp_path / "mock.wav", threading.Event(), None)
    assert not speech.parse(words) and provider == "Ubuntu GPU"
    assert len(seen) == 1 and not seen[0].gpu_cleanup_enabled
    assert seen[0].provider_strategy == "ubuntu-gpu-only"
    assert cfg.gpu_cleanup_enabled and cfg.provider_strategy == "ubuntu-gpu-preferred"


@pytest.fixture
def rig(monkeypatch, tmp_path):
    target = desktop.Target(101, 50, 107, "Chrome")
    sim = SimpleNamespace(target=target, calls=[], now=100., text="next tab", frames=0)
    def record(path, stop):
        assert stop.wait(3)
        path.write_bytes(b"synthetic"*40)
    def inspect(window, intent):
        sim.frames += 1
        return [12, 40, 88, 32] if intent.label else "selected-tab"
    def execute(window, intent, evidence, valid):
        assert valid() and evidence == "selected-tab" and window == target
        sim.calls.append(intent.action)
        return "Verified"
    host = SimpleNamespace(settings={}, client_enabled=True, record_audio=record,
                           create_recording_file_path=lambda: tmp_path/"test.wav",
                           cleanup_recording_file=lambda p: p.unlink(missing_ok=True),
                           _set_pyaudio_capture_pending=lambda v: None,
                           _transcription_state_lock=threading.RLock(), is_transcription_busy=lambda: False)
    adapter = SimpleNamespace(foreground=lambda: sim.target, inspect=inspect, execute=execute)
    host.commands = sim.cmd = voice.Commands(host, adapter, clock=lambda: sim.now)
    sim.owner = DesktopDictationController(host)
    sim.owner.mouse_ready = True
    sim.owner.mouse = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(voice, "recognize", lambda *args: (sim.text, "Local Whisper"))
    def speak():
        assert sim.owner.command_edge("f8", True)
        assert sim.owner.command_edge("f8", True)  # autorepeat
        sim.now += .5
        assert sim.owner.command_edge("f8", False)
        sim.cmd.worker.join(3)
        assert not sim.cmd.worker.is_alive()
        assert not (tmp_path/"test.wav").exists()
    sim.speak = speak
    return sim


def test_default_and_preview_do_not_inspect_labels_or_send_input(rig):
    c = rig.cmd
    assert not rig.owner.command_edge("f8", True)
    c.configure(True, False, False, "f8")
    rig.speak()
    assert c.snapshot()["title"] == "Next tab"
    assert not c.approve(c.serial)
    assert rig.frames == 0 and rig.calls == []
    assert c.history[0]["action"] == "Next tab"
    c.configure(False, True, True, "f9")
    assert not (c.read or c.actions or c.history)
    c.host.settings["dictation_primary_key"] = "f8"
    with pytest.raises(ValueError):
        c.configure(True, True, True, "f8")


def test_single_use_explicit_approval(rig):
    c = rig.cmd
    c.configure(True, True, False, "f8")
    rig.speak()
    assert c.phase == "review" and not rig.calls
    assert not c.approve(c.serial-1)
    c.panel = (0, 0, 300, 150)
    c.mouse(40, 40, True)
    assert c.approve(c.serial)
    c.worker.join(2)
    assert not c.approve(c.serial)
    assert rig.calls == ["next tab"]


@pytest.mark.parametrize("change", ["expired", "focus", "takeover", "wheel", "cancel", "off", "disconnect", "wake"])
def test_interruptions_retire_unspent_approval(rig, change):
    c = rig.cmd
    c.configure(True, True, True, "f8")
    rig.speak()
    if change == "expired":
        rig.now += 16
    if change == "focus":
        rig.target = desktop.Target(102, 50, 107, "Chrome")
    if change == "takeover":
        c.mouse(40, 40, True)
    if change == "wheel":
        rig.owner._scroll()
    if change == "cancel":
        c.cancel()
    if change == "off":
        c.configure(False, False, False, "f8")
    if change == "disconnect":
        c.poll(False)
    if change == "wake":
        c.host._feedback_modifiers = set()
        c.host._feedback_coordinator = None
        c.host.recording = False
        rig.owner._reset_input_after_gap()
    assert not c.approve(c.serial)
    assert rig.calls == []


def test_expired_audio_never_becomes_a_new_proposal(rig, monkeypatch):
    c = rig.cmd
    c.configure(True, True, True, "f8")
    entered = threading.Event()
    done = threading.Event()
    def wait(*a):
        entered.set()
        done.wait(3)
        return "next tab", "Ubuntu GPU"
    monkeypatch.setattr(voice, "recognize", wait)
    c.start()
    rig.now += 1
    c.release()
    assert entered.wait(2)
    c.cancel()
    assert not c.start()
    done.set()
    c.worker.join(3)
    assert not c.busy() and not c.approve(c.serial) and not rig.calls


def test_read_only_highlight(rig):
    c = rig.cmd
    rig.text = "highlight Search"
    c.configure(True, True, False, "f8")
    rig.speak()
    assert not c.rect and not rig.frames
    c.configure(True, True, True, "f8")
    rig.speak()
    assert c.rect and not c.approve(c.serial)
    assert "search" not in repr(c.history).lower()
    rig.target = None
    c.poll()
    assert not c.rect and not rig.calls


def test_highlight_requires_a_unique_exact_match():
    item = dict(name="Settings", rect=[-90, 20, 30, 40])
    assert desktop.match_label(" settings ", [item]) == item["rect"]
    for items in ([], [item, item], [dict(item, name="Reset settings")]):
        with pytest.raises(speech.Unavailable):
            desktop.match_label("settings", items)


def test_dispatch_rechecks_selected_tab_and_verifies_effect(monkeypatch):
    target = desktop.Target(1, 2, 3, "Edge")
    monkeypatch.setattr(desktop, "foreground", lambda: target)
    monkeypatch.setattr(desktop, "_ordinary_process", lambda pid: True)
    monkeypatch.setattr("utils.dictation_integration.desktop_target", lambda: 3)
    selected = ["b", "a", "b"]
    def probe(*_):
        return dict(id="test", tabs=["a","b"], selected=selected.pop(0))
    monkeypatch.setattr(desktop, "probe", probe)
    sent = []
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent.append(keys))
    evidence = ("test", ("a","b"), "a")
    with pytest.raises(speech.Unavailable):
        desktop.execute(target, speech.Intent("next tab"), evidence, lambda: True)
    assert not sent
    message = desktop.execute(target, speech.Intent("next tab"), evidence, lambda: True)
    assert message.startswith("Verified") and sent == [(17,9)]


def test_only_a_physical_enabled_command_key_can_be_reserved():
    from utils.hotkeys import create_global_listener
    suppressed = []
    listener = create_global_listener(
        on_press=lambda k: None, on_release=lambda k: None,
        command_edge=lambda name, down: name == "f8",
        listener_factory=lambda **kw: SimpleNamespace(**kw, suppress_event=lambda: suppressed.append(True)),
        platform_name="win32")
    hook = listener.win32_event_filter
    assert hook(256, SimpleNamespace(vkCode=0x77, flags=16)) is False
    assert hook(256, SimpleNamespace(vkCode=0x78, flags=0)) is True
    assert hook(256, SimpleNamespace(vkCode=0x77, flags=0)) is False
    assert suppressed == [True]
