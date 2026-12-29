"""No provider, physical microphone, speakers or network are required."""
from types import SimpleNamespace
import threading

import pytest

from utils import spoken_reply as local
from utils.voice_commands import Commands, Request

pytestmark = pytest.mark.core_headless


class Output:
    def __init__(self):
        self.stdin = None
        self.returncode = None
        self.seen = []
        self.received = threading.Event()
        self.release = threading.Event()
        self.killed = 0

    def communicate(self, input, timeout):
        self.seen.append(input)
        self.received.set()
        assert self.release.wait(3.)
        if self.returncode is None:
            self.returncode = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        assert self.release.is_set()

    def kill(self):
        self.killed += 1
        self.returncode = 1
        self.release.set()


@pytest.mark.parametrize("line", [
    " ", "API key: pretend", "My password is placeholder", "Please type your PIN",
    "Verify your one-time code", "Your code is 123456", "My email is hello@example.test",
    "Please click https://example.test", "<speak>Never use markup</speak>",
    "sk-proj-" + "z" * 40, "Card 1111 2222 3333 4444", "Read my passphrase", "x" * 1201,
])
def test_sensitive_or_non_plain_text_stays_silent(line):
    reader = local.LocalReader(None, launch=lambda: pytest.fail("unexpected output"))
    assert not reader.speak(line)
    assert line not in reader.error or not line.strip()
    assert not reader.speak(line, automatic=True)
    assert not reader.active and not reader.guarded and not reader.error


def test_speech_is_bounded_and_retains_normal_unicode():
    assert local.speakable("  Café\n 12 × 3. ", automatic=True) == "Café 12 × 3."
    assert not local.speakable("A" * 361, automatic=True)
    assert local.speakable("B" * 361, automatic=False) == "B" * 361


def test_text_travels_over_stdin_only_and_stop_interrupts_playback(monkeypatch):
    from utils import screen_windows

    now = [100.]
    out, calls = Output(), []
    monkeypatch.setattr(local, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(screen_windows, "reader", lambda: "C:/Example folder/ScreenReader.exe")
    monkeypatch.setattr(local.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    def launch(args, **kwargs):
        calls.append((args, kwargs))
        return out
    monkeypatch.setattr(local.subprocess, "Popen", launch)
    reader = local.LocalReader(None, clock=lambda: now[0])
    assert reader.speak("Answer café.")
    assert out.received.wait(2)
    assert reader.active and reader.guarded
    assert not reader.speak("No overlapping speech.")
    assert out.seen == ["Answer café.".encode("utf-8")]
    assert calls[0][0] == ["C:/Example folder/ScreenReader.exe", "speak"]
    assert not calls[0][1].get("shell") and calls[0][1]["stdin"] == local.subprocess.PIPE
    assert "café" not in repr(calls)
    reader.stop()
    reader.worker.join(2)
    assert out.killed == 1 and not reader.active and reader.guarded
    now[0] += local.ECHO_TAIL + .01
    assert not reader.guarded and not reader.error


def test_unreleased_passive_mic_keeps_voice_quiet():
    yields = []
    passive = SimpleNamespace(notify_yield=lambda: yields.append(1), wait_until_released=lambda timeout: False)
    host = SimpleNamespace(_passive_listener=passive)
    reader = local.LocalReader(host, launch=lambda: pytest.fail("must yield before speaking"))
    assert reader.speak("Which column?")
    reader.worker.join(1)
    assert yields and not reader.active and "Pause listening" in reader.error


def test_late_launch_after_stop_cannot_speak_or_cancel_new_reply():
    first = Output()
    second = Output()
    entered = threading.Event()
    proceed = threading.Event()
    def late():
        entered.set()
        assert proceed.wait(2)
        return first
    reader = local.LocalReader(None, launch=late)
    reader.speak("Earlier question")
    previous = reader.worker
    assert entered.wait(1)
    reader.stop()
    reader._launch = lambda: second
    assert reader.speak("Current reply")
    assert second.received.wait(2)
    proceed.set()
    previous.join(2)
    assert first.killed and not first.seen
    assert reader.active and not second.killed
    reader.stop()
    reader.worker.join(2)


def test_local_error_does_not_reveal_reply_text_or_try_a_cloud_service():
    def broken():
        raise OSError("Secret here")
    reader = local.LocalReader(None, launch=broken)
    assert reader.speak("Short question")
    reader.worker.join(2)
    assert not reader.active and "Windows" in reader.error and "Secret" not in reader.error


def _answer(monkeypatch, *, spoken=True, opted_in=True):
    from utils import task_openai
    monkeypatch.setattr(task_openai, "resolve_openai_key", lambda *_: "fixture")
    now = [100.]
    host = SimpleNamespace(settings={"assistant_speak_replies": opted_in, "assistant_voice_followups": True},
                           client_enabled=True)
    c = Commands(host, None, clock=lambda: now[0])
    out = Output()
    c.speaker._launch = lambda: out
    c.enabled = c.actions = c.assistant.enabled = c.assistant.tasks = True
    job = c.request = Request(1, now[0], None, voice=spoken)
    c.record_conversation(goal="Help with this", kind="question", reply="Which column?")
    c._finish(job, "More information needed")
    return c, out, now


def test_reply_timer_runs_after_voice_playback_and_echo_window(monkeypatch):
    c, out, now = _answer(monkeypatch)
    try:
        assert out.received.wait(2) and c.snapshot()["readingReply"]
        assert "Which column" not in repr(c.snapshot())
        now[0] += 22
        c.poll()
        assert c.snapshot()["followupSeconds"] == 12
        assert c.listen_after > now[0] and c.assistant.live
        out.release.set()
        c.speaker.worker.join(2)
        assert not c.speaker.active and c.speaker.guarded
        now[0] += .4
        c.poll()
        assert c.listen_after > now[0]
        now[0] += .7
        c.poll()
        assert c.listen_after < now[0] and not c.speaker.guarded
        assert c.snapshot()["followupSeconds"] == 12
    finally:
        c.cancel()


@pytest.mark.parametrize("spoken,opted_in", [(True, False), (False, True)])
def test_manual_read_and_dismiss_while_automatic_readout_off(monkeypatch, spoken, opted_in):
    c, out, _ = _answer(monkeypatch, spoken=spoken, opted_in=opted_in)
    assert not c.speaker.active and not out.seen
    assert c.read_reply() and out.received.wait(2)
    assert not c.assistant.live
    c.clear_conversation()
    c.speaker.worker.join(2)
    assert out.killed and not c.speaker.active and not c.read_reply()


def test_read_cannot_overlap_an_existing_dictation(monkeypatch):
    c, out, _ = _answer(monkeypatch, spoken=False)
    c.host.is_transcription_busy = lambda: True
    assert not c.read_reply() and not out.seen
    assert c.conversation_card()["reply"] == "Which column?"


@pytest.mark.parametrize("interrupt", ("listen", "held", "cancel", "type"))
def test_manual_interrupt_waits_for_speaker_or_discards_mic_without_sending_audio(monkeypatch, tmp_path, interrupt):
    c, out, now = _answer(monkeypatch)
    assert out.received.wait(2)
    c.desktop = SimpleNamespace(foreground=lambda: None)
    c.host.RATE = 16000
    c.host.create_recording_file_path = lambda: str(tmp_path / "not-written.wav")
    c.host.cleanup_recording_file = lambda path: None
    c.host._set_pyaudio_capture_pending = lambda flag: None
    entered, ready, wake = threading.Event(), threading.Event(), threading.Event()
    calls = []
    def record(path, stop, endpoint):
        calls.append(("guarded", c.speaker.guarded))
        entered.set()
        assert stop.wait(2)

    def quiet(stop):
        ready.set()
        assert wake.wait(2)
        if stop.is_set():
            return False
        now[0] += local.ECHO_TAIL + .01
        return True

    c.host.record_audio = record
    monkeypatch.setattr(c.speaker, "wait_for_quiet", quiet, raising=False)
    monkeypatch.setattr("utils.voice_commands.recognize", lambda *_: calls.append("sent"))
    try:
        c.host._dictation_controller = SimpleNamespace(listen_hands_free=lambda: (
            setattr(c.assistant, "live", True) or c.start(continuing=True)))
        c.assistant.tasks = False  # No speculative capture is needed for this test.
        if interrupt == "held":
            assert c.start()
        else:
            c.listen()
        assert ready.wait(1) and not entered.is_set() and c.snapshot()["micPending"]
        assert out.killed and not c.speaker.active
        if interrupt == "cancel":
            c.cancel()
        elif interrupt == "type":
            assert c.pause_listening() and c.conversation_card()["reply"] == "Which column?"
        wake.set()
        if interrupt in ("held", "listen"):
            assert entered.wait(1) and not c.snapshot()["micPending"]
            assert c.pause_listening()
        c.worker.join(2)
        assert calls == ([("guarded", False)] if interrupt in ("held", "listen") else [])
        assert not c.busy()
    finally:
        wake.set()
        c.cancel()
        c.worker.join(2)


def test_local_voice_tail_can_be_interrupted_and_never_delays_idle_mic():
    now = [100.]
    voice = local.LocalReader(None, clock=lambda: now[0])
    stop = threading.Event()
    assert voice.wait_for_quiet(stop)
    voice._quiet_until = 100.5
    stop.set()
    assert not voice.wait_for_quiet(stop)
    waits = []
    def elapsed(seconds):
        waits.append(seconds)
        now[0] += seconds
        return False
    assert voice.wait_for_quiet(SimpleNamespace(wait=elapsed, is_set=lambda: False))
    assert waits == [.5] and not voice.guarded
