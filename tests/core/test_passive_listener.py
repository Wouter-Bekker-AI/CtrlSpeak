"""Headless unit tests for IsolatedPhraseGate, Stage-2 route policy, and cooperative PortAudio yield."""
from __future__ import annotations

from contextlib import contextmanager
import struct
import threading
import time
from types import SimpleNamespace

import pytest

from utils import key_phrases as kp
from utils import passive_listener as pl
from utils.transcription_backend import BackendConfig, TranscriptionResult

pytestmark = pytest.mark.core_headless


def _pcm_chunk(ms: int, amplitude: int, *, rate: int = 16000) -> bytes:
    samples = int(rate * ms / 1000)
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


def _feed_chunks(gate: pl.IsolatedPhraseGate, total_ms: int, amplitude: int, *, chunk_ms: int = 20, now: float = 10.0):
    events = []
    elapsed = 0
    while elapsed < total_ms:
        step = min(chunk_ms, total_ms - elapsed)
        events.extend(gate.feed(_pcm_chunk(step, amplitude, rate=gate.rate), now=now))
        elapsed += step
    return events


# ---------------- Stage-1 IsolatedPhraseGate ----------------

def test_gate_emits_candidate_with_preroll_for_clean_isolated_phrase():
    gate = pl.IsolatedPhraseGate(rate=16000, sensitivity="balanced", max_speech_ms=1750)
    assert _feed_chunks(gate, 600, 0) == []
    assert _feed_chunks(gate, 420, 6000) == []
    events = _feed_chunks(gate, 380, 0)
    assert len(events) == 1
    ev = events[0]
    assert ev.kind == "candidate"
    assert ev.voiced_ms == pytest.approx(420.0, abs=30.0)
    # PCM includes pre-roll (250ms) + speech (420ms) + hangover (350ms)
    total_ms = (len(ev.pcm) // 2) * 1000.0 / gate.rate
    assert total_ms >= 900.0


def test_gate_monologue_guard_blocks_speech_without_pre_silence():
    gate = pl.IsolatedPhraseGate(rate=16000, sensitivity="balanced", max_speech_ms=1750)
    # Only 200ms silence (< 550ms pre_silence_ms) before speech starts!
    assert _feed_chunks(gate, 200, 0) == []
    events = _feed_chunks(gate, 300, 6000)
    assert [e.kind for e in events] == ["discarded"]
    assert events[0].reason == "no_pre_silence"
    # Remains latched while speech continues, then resets after >= 650ms continuous silence
    assert _feed_chunks(gate, 400, 6000) == []
    assert _feed_chunks(gate, 700, 0) == []
    # Now an isolated phrase succeeds!
    assert _feed_chunks(gate, 360, 6000) == []
    ok = _feed_chunks(gate, 380, 0)
    assert len(ok) == 1 and ok[0].kind == "candidate"


def test_gate_drops_short_click_and_long_sentence_before_stt():
    gate = pl.IsolatedPhraseGate(rate=16000, sensitivity="balanced", max_speech_ms=1500)
    # 1. Click / cough (100ms < 180ms min_speech_ms) -> discarded "too_short"
    assert _feed_chunks(gate, 600, 0) == []
    assert _feed_chunks(gate, 100, 7000) == []
    short_ev = _feed_chunks(gate, 400, 0)
    assert len(short_ev) == 1 and short_ev[0].kind == "discarded" and short_ev[0].reason == "too_short"

    # 2. Long explanation (> 1500ms ceiling) -> discarded IMMEDIATELY before hangover
    assert _feed_chunks(gate, 600, 0) == []
    long_ev = _feed_chunks(gate, 1600, 7000)
    assert len(long_ev) == 1 and long_ev[0].kind == "discarded" and long_ev[0].reason == "oversized_speech"
    # Latched oversized: additional talking + short pause cannot emit a candidate
    assert _feed_chunks(gate, 300, 0) == []
    assert _feed_chunks(gate, 400, 7000) == []
    assert _feed_chunks(gate, 400, 0) == []


def test_gate_cue_suppression_ignores_playback_echo():
    gate = pl.IsolatedPhraseGate(rate=16000, sensitivity="balanced", max_speech_ms=1750)
    assert _feed_chunks(gate, 600, 0, now=1.0) == []
    gate.suppress_until(2.0)
    assert _feed_chunks(gate, 400, 9000, now=1.5) == []
    assert _feed_chunks(gate, 400, 0, now=1.8) == []


# ---------------- Stage-2 Route Policy ----------------

def test_route_readiness_and_ubuntu_gpu_openai_rejects_tiny_provider():
    api_cfg = BackendConfig("api", "https://gateway.example", "tok", "active_field_on_enter", provider_strategy="openai-only")
    bundled_cfg = BackendConfig("bundled", "http://127.0.0.1:8765", None, "disabled")

    assert pl.check_route_readiness("ubuntu-gpu-openai", backend_config=api_cfg, has_openai_key=True).ready is True
    assert pl.check_route_readiness("ubuntu-gpu-openai", backend_config=bundled_cfg, has_openai_key=True).ready is False
    assert pl.check_route_readiness("local-whisper", backend_config=bundled_cfg, local_model_ready=True).ready is True
    assert pl.check_route_readiness("local-whisper", backend_config=bundled_cfg, local_model_ready=False).ready is False

    seen_calls = []

    def make_client(provider_used, text="Hey Skydive"):
        def factory(cfg, *, timeout_seconds=12.0, openai_api_key=None):
            seen_calls.append((cfg.provider_strategy, cfg.gpu_cleanup_enabled, cfg.feedback_capture_method, openai_api_key))
            return SimpleNamespace(
                transcribe=lambda path: TranscriptionResult(
                    text=text,
                    transcription_id="tx-1",
                    raw_text=text,
                    metadata={"provider_used": provider_used},
                )
            )
        return factory

    pcm = _pcm_chunk(300, 4000)

    # Default ubuntu-gpu-openai: passes OpenAI key, disables cleanup/feedback, accepts GPU and OpenAI, REJECTS tiny!
    gpu_ok = pl.transcribe_passive_clip(
        pcm, 16000, route="ubuntu-gpu-openai", backend_config=api_cfg,
        client_factory=make_client("ubuntu-gpu-large-v3-turbo"),
        openai_key_provider=lambda: "sk-user-key",
    )
    assert gpu_ok.text == "Hey Skydive" and gpu_ok.rejected_reason == ""

    openai_ok = pl.transcribe_passive_clip(
        pcm, 16000, route="ubuntu-gpu-openai", backend_config=api_cfg,
        client_factory=make_client("openai-gpt-transcribe"),
        openai_key_provider=lambda: "sk-user-key",
    )
    assert openai_ok.text == "Hey Skydive"

    tiny_rejected = pl.transcribe_passive_clip(
        pcm, 16000, route="ubuntu-gpu-openai", backend_config=api_cfg,
        client_factory=make_client("nova-tiny-whisper"),
        openai_key_provider=lambda: "sk-user-key",
    )
    assert tiny_rejected.text is None and tiny_rejected.rejected_reason == "tiny_provider_rejected"

    # ubuntu-gpu-only and private-lan-free MUST strip OpenAI key (explicit "")!
    lan_only = pl.transcribe_passive_clip(
        pcm, 16000, route="ubuntu-gpu-only", backend_config=api_cfg,
        client_factory=make_client("ubuntu-gpu-large-v3-turbo"),
        openai_key_provider=lambda: "sk-user-key",
    )
    assert lan_only.text == "Hey Skydive"

    lan_free_tiny = pl.transcribe_passive_clip(
        pcm, 16000, route="private-lan-free", backend_config=api_cfg,
        client_factory=make_client("nova-tiny-whisper"),
        openai_key_provider=lambda: "sk-user-key",
    )
    assert lan_free_tiny.text == "Hey Skydive"

    lan_free_blocks_openai = pl.transcribe_passive_clip(
        pcm, 16000, route="private-lan-free", backend_config=api_cfg,
        client_factory=make_client("openai-gpt-transcribe"),
        openai_key_provider=lambda: "sk-user-key",
    )
    assert lan_free_blocks_openai.text is None and lan_free_blocks_openai.rejected_reason == "openai_provider_rejected"

    assert seen_calls[0] == ("ubuntu-gpu-preferred", False, "disabled", "sk-user-key")
    assert seen_calls[3] == ("ubuntu-gpu-only", False, "disabled", "")
    assert seen_calls[4] == ("private-first", False, "disabled", "")


def test_local_whisper_route_seeds_initial_prompt_and_cleans_temp_wav(monkeypatch):
    seen_kwargs = []
    seen_paths = []

    class FakeModel:
        def transcribe(self, path, **kwargs):
            seen_paths.append(path)
            seen_kwargs.append(kwargs)
            return ([SimpleNamespace(text="Scroll down")], SimpleNamespace(language="en"))

    rec = pl.transcribe_passive_clip(
        _pcm_chunk(260, 4000),
        16000,
        route="local-whisper",
        phrases=kp.default_key_phrases(),
        local_transcriber_provider=lambda: FakeModel(),
    )
    assert rec.text == "Scroll down" and rec.provider == "local-whisper"
    assert "Hey Skydive" in seen_kwargs[0]["initial_prompt"]
    assert "Scroll down" in seen_kwargs[0]["initial_prompt"]
    assert seen_kwargs[0]["vad_filter"] is False
    assert seen_kwargs[0]["beam_size"] == 1
    from pathlib import Path
    assert not Path(seen_paths[0]).exists()


# ---------------- Cooperative PortAudio Yield & Preemption ----------------

def test_passive_listener_triggers_cooldown_and_hides_unrecognized_speech():
    pa_lock = threading.Lock()
    yield_event = threading.Event()
    chunks = (
        [_pcm_chunk(20, 0)] * 32          # 640 ms silence
        + [_pcm_chunk(20, 7000)] * 18     # 360 ms speech -> phrase 1
        + [_pcm_chunk(20, 0)] * 22        # 440 ms hangover
        + [_pcm_chunk(20, 0)] * 32        # 640 ms silence
        + [_pcm_chunk(20, 7000)] * 18     # 360 ms speech -> phrase 2 (cooldown)
        + [_pcm_chunk(20, 0)] * 22        # 440 ms hangover
        + [_pcm_chunk(20, 0)] * 32        # 640 ms silence
        + [_pcm_chunk(20, 7000)] * 18     # 360 ms speech -> unrecognized private speech
        + [_pcm_chunk(20, 0)] * 22
    )
    chunk_iter = iter(chunks)
    done_feeding = threading.Event()

    class FakeStream:
        def read(self, frames, exception_on_overflow=False):
            # This scenario has three sequential recognitions. A fake stream
            # with no audio clock can otherwise deliver 4.3 seconds of PCM
            # in a single GIL timeslice. Wait only for the previous decoder
            # to finish, not an arbitrary wall-clock delay between chunks.
            while listener._stt_active and not listener._stop_event.is_set():
                time.sleep(.001)
            try:
                return next(chunk_iter)
            except StopIteration:
                done_feeding.set()
                time.sleep(0.01)
                return _pcm_chunk(20, 0)

        def stop_stream(self):
            pass

        def close(self):
            pass

    @contextmanager
    def fake_pa(*, blocking: bool):
        if not pa_lock.acquire(blocking=blocking):
            yield None
            return
        try:
            yield SimpleNamespace(open=lambda **kw: FakeStream())
        finally:
            pa_lock.release()

    replies = iter([
        pl.PassiveRecognition("Hey sky dive", provider="ubuntu-gpu-large-v3-turbo"),
        pl.PassiveRecognition("Hey Skydive", provider="ubuntu-gpu-large-v3-turbo"),
        pl.PassiveRecognition("my secret private password sentence", provider="ubuntu-gpu-large-v3-turbo"),
    ])
    stt_done = threading.Event()
    stt_count = [0]

    def fake_transcribe(pcm, rate, **kw):
        stt_count[0] += 1
        out = next(replies, pl.PassiveRecognition(None))
        if stt_count[0] >= 3:
            stt_done.set()
        return out

    injected = []
    feedbacks = []
    listener = pl.PassivePhraseListener(
        pyaudio_context=fake_pa,
        yield_event=yield_event,
        is_busy=lambda: False,
        is_client_enabled=lambda: True,
        transcribe_fn=fake_transcribe,
        inject_fn=lambda target, **kw: (injected.append(target) or kp.InjectionResult(True, "injected", target, "hotkey")),
        feedback_fn=lambda mode, phrase, label: feedbacks.append((mode, phrase, label)),
        route_check_fn=lambda r: pl.PassiveRouteStatus(True, r, "Ready"),
        cooldown_s=10.0,
        resume_settle_s=0.0,
    )
    # Disable cue suppression delay inside synthetic chunk stream
    listener.suppress_for = lambda seconds=0.0: None
    listener.reconfigure(enabled=True, phrases=kp.default_key_phrases(), feedback="tick")
    try:
        assert done_feeding.wait(3.0)
        assert stt_done.wait(3.0)
        # Allow final worker to record its event
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and listener.snapshot()["discardedCount"] < 1:
            time.sleep(0.01)
        assert injected == ["ctrl+shift+space"]
        assert feedbacks == [("tick", "Hey Skydive", "Ctrl + Shift + Space")]
        snap = listener.snapshot()
        assert snap["discardedCount"] >= 1
        # Privacy: unrecognized private speech MUST NEVER appear in snapshot/events!
        assert "secret" not in repr(snap)
        assert "password" not in repr(snap)
        outcomes = [ev["outcome"] for ev in snap["recentEvents"]]
        assert "triggered" in outcomes and "blocked" in outcomes and "discarded" in outcomes
    finally:
        assert listener.stop(timeout=2.0) is True


def test_passive_listener_yields_portaudio_fast_and_aborts_inflight_stt_on_preemption():
    pa_lock = threading.Lock()
    active_instances = [0]
    max_concurrent = [0]
    yield_event = threading.Event()
    stream_opened = threading.Event()
    stt_started = threading.Event()
    stt_release = threading.Event()

    chunks = (
        [_pcm_chunk(20, 0)] * 32
        + [_pcm_chunk(20, 7000)] * 18
        + [_pcm_chunk(20, 0)] * 22
    )
    chunk_iter = iter(chunks)

    class FakeStream:
        def read(self, frames, exception_on_overflow=False):
            stream_opened.set()
            try:
                return next(chunk_iter)
            except StopIteration:
                time.sleep(0.015)
                return _pcm_chunk(20, 0)

        def stop_stream(self):
            pass

        def close(self):
            pass

    @contextmanager
    def fake_pa(*, blocking: bool):
        if not pa_lock.acquire(blocking=blocking):
            yield None
            return
        active_instances[0] += 1
        max_concurrent[0] = max(max_concurrent[0], active_instances[0])
        try:
            yield SimpleNamespace(open=lambda **kw: FakeStream())
        finally:
            active_instances[0] -= 1
            pa_lock.release()

    injected = []

    def slow_transcribe(pcm, rate, *, cancel_event=None, **kw):
        stt_started.set()
        stt_release.wait(2.0)
        return pl.PassiveRecognition("Copy this", provider="ubuntu-gpu-large-v3-turbo")

    listener = pl.PassivePhraseListener(
        pyaudio_context=fake_pa,
        yield_event=yield_event,
        is_busy=lambda: False,
        is_client_enabled=lambda: True,
        transcribe_fn=slow_transcribe,
        inject_fn=lambda target, **kw: (injected.append(target) or kp.InjectionResult(True, "injected", target, "hotkey")),
        route_check_fn=lambda r: pl.PassiveRouteStatus(True, r, "Ready"),
        resume_settle_s=0.0,
    )
    listener.reconfigure(enabled=True, phrases=kp.default_key_phrases())
    try:
        assert stream_opened.wait(2.0)
        assert stt_started.wait(2.0)

        # Simulate Hold-Ctrl foreground capture taking over while passive STT is in flight!
        t0 = time.monotonic()
        yield_event.set()
        listener.notify_yield()
        assert listener.wait_until_released(timeout=0.5) is True
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25

        # Foreground acquires single-owner PortAudio with ZERO overlap!
        with fake_pa(blocking=True) as fg_pa:
            assert fg_pa is not None
            assert max_concurrent[0] == 1

        # Release the preempted STT thread: it MUST NOT inject keys!
        stt_release.set()
        time.sleep(0.05)
        assert injected == []
    finally:
        stt_release.set()
        assert listener.stop(timeout=2.0) is True


class _Meter:
    def __init__(self, state="quiet"):
        self.level = state
        self.running = False

    def start(self):
        self.running = True

    def state(self):
        return self.level

    def stop(self):
        self.running = False


def _test_listener(decode, sent, *, meter=None, destination=None):
    listener = pl.PassivePhraseListener(
        pyaudio_context=lambda **kw: pytest.fail("unexpected microphone"),
        yield_event=threading.Event(), is_busy=lambda: False, is_client_enabled=lambda: True,
        route_check_fn=lambda r: pl.PassiveRouteStatus(True, r, "Ready"),
        transcribe_fn=decode, playback_guard=meter, input_destination=destination,
        inject_fn=lambda target, **kw: (sent.append(target) or kp.InjectionResult(True, "injected", target, "hotkey")),
    )
    listener.start = lambda: None
    listener.reconfigure(enabled=True, pause_for_playback=meter is not None)
    return listener


def _decode_one(listener):
    listener._process_candidate(
        b"synthetic", 16000, generation=listener._generation, cancel=threading.Event(),
        route=listener._route, match_mode="balanced", feedback="silent", phrases=kp.default_key_phrases(),
    )


@pytest.mark.parametrize("change", ["phrase", "route", "mode", "yield", "playback", "disable"])
def test_delayed_phrase_cannot_act_after_settings_or_capture_change(change):
    sent = []
    meter = _Meter()
    def delayed(*args, **kwargs):
        if change == "phrase":
            listener.reconfigure(phrases=[dict(id="new", phrase="Paste this", target="ctrl+c")])
        elif change == "route":
            listener.reconfigure(route="ubuntu-gpu-only")
        elif change == "mode":
            listener.reconfigure(match_mode="strict")
        elif change == "yield":
            listener.notify_yield()
        elif change == "playback":
            meter.level = "playing"
        elif change == "disable":
            listener.reconfigure(enabled=False)
        return pl.PassiveRecognition("Paste this")
    listener = _test_listener(delayed, sent, meter=meter)
    _decode_one(listener)
    assert sent == [] and not listener._last_trigger_by_id


def test_late_shortcut_is_bound_to_foreground_focus_but_voice_activation_is_independent():
    destination = [("window", 32, 33)]
    sent = []
    def delayed(*args, **kwargs):
        destination[0] = ("window", 32, 34)
        return pl.PassiveRecognition("Paste this")
    listener = _test_listener(delayed, sent, destination=lambda: destination[0])
    _decode_one(listener)
    assert not sent and "Focus" in listener.snapshot()["recentEvents"][0]["reason"]
    _decode_one(listener)
    assert sent == ["ctrl+v"]
    destination[0] = None
    listener._transcribe_fn = lambda *a, **kw: pl.PassiveRecognition("Hey assistant")
    _decode_one(listener)
    assert sent == ["ctrl+v", "action:agent_listen"]


def test_failed_recognition_never_echoes_error_or_untrusted_speech():
    def failing(*a, **kw):
        raise RuntimeError("private audio content")
    listener = _test_listener(failing, [])
    _decode_one(listener)
    assert "private audio" not in str(listener.snapshot())
    assert listener.snapshot()["recentEvents"][0]["reason"] == "Recognition failed"


def test_output_suppression_releases_device_then_rearms_with_fresh_pcm():
    meter = _Meter("playing")
    opened, closed, fired = threading.Event(), threading.Event(), threading.Event()
    clips = []
    class Stream:
        def __init__(self):
            self.chunks = iter([0]*34 + [7000]*18 + [0]*25)
        def read(self, frames, exception_on_overflow=False):
            time.sleep(.001)
            return _pcm_chunk(20, next(self.chunks, 0))
        def stop_stream(self):
            pass
        def close(self):
            closed.set()

    @contextmanager
    def fake_audio(**kw):
        opened.set()
        yield SimpleNamespace(open=lambda **kw: Stream())

    def decode(pcm, *a, **kw):
        clips.append(len(pcm))
        return pl.PassiveRecognition("Copy this")

    listener = pl.PassivePhraseListener(
        pyaudio_context=fake_audio, playback_guard=meter, resume_settle_s=0,
        yield_event=threading.Event(), is_busy=lambda: False, is_client_enabled=lambda: True,
        route_check_fn=lambda r: pl.PassiveRouteStatus(True, r, "Ready"), transcribe_fn=decode,
        inject_fn=lambda target, **kw: fired.set() or kp.InjectionResult(True, "injected", target, "hotkey"))
    try:
        listener.reconfigure(enabled=True, pause_for_playback=True)
        assert meter.running and listener.snapshot()["runtimeState"] == "paused_playback"
        assert not opened.wait(.12) and not clips
        meter.level = "unavailable"
        assert listener.snapshot()["runtimeState"] == "paused_meter"
        assert not opened.wait(.12) and not clips
        meter.level = "quiet"
        assert fired.wait(2) and len(clips) == 1
        meter.level = "playing"
        assert closed.wait(1) and listener.wait_until_released()
        assert listener.snapshot()["runtimeState"] == "paused_playback"
    finally:
        assert listener.stop() and not meter.running


def test_playback_meter_is_fail_closed_and_waits_for_quiet():
    clock = [10.]
    guard = pl.PlaybackGuard(clock=lambda: clock[0])
    session = guard._stop = threading.Event()
    assert guard.state() == "unavailable"
    for i in range(10):
        guard._record(session, .0001)
        clock[0] += .1
    assert guard.state() == "quiet"
    guard._record(session, .15)
    assert guard.state() == "playing"
    clock[0] += .36
    guard._record(session, .0)
    assert guard.state() == "playing"
    clock[0] += .31
    guard._record(session, .0)
    assert guard.state() == "quiet"
    clock[0] += .55
    assert guard.state() == "unavailable"
    for bad in (-.1, 1.5, float("nan"), None):
        guard._record(session, bad)
        assert guard.state() == "unavailable"
    guard.stop()
    guard._record(session, .0)
    assert guard.state() == "unavailable"


def test_output_peak_reader_runs_only_when_requested_and_releases_the_meter():
    sampled, released = threading.Event(), threading.Event()

    @contextmanager
    def fixture():
        try:
            yield lambda: sampled.set() or .4
        finally:
            released.set()

    guard = pl.PlaybackGuard(meter=fixture)
    assert not sampled.is_set()
    guard.start()
    guard.start()
    assert sampled.wait(2)
    limit = time.monotonic() + 1
    while guard.state() != "playing" and time.monotonic() < limit:
        time.sleep(.01)
    assert guard.state() == "playing"
    guard.stop()
    assert released.wait(2)
    assert guard.state() == "unavailable"


def test_windows_default_output_probe_accepts_only_a_scalar_or_reports_missing_device():
    import sys
    from utils.playback_guard import windows_peak
    if sys.platform != "win32":
        with pytest.raises(OSError), windows_peak():
            pytest.fail("A non-Windows machine should not load Windows COM")
        return
    result = []
    def check():
        try:
            with windows_peak() as peak:
                result.append(peak())
        except OSError as exc:
            result.append(str(exc))
    worker = threading.Thread(target=check, daemon=True)
    worker.start()
    worker.join(5)
    assert result
    if isinstance(result[0], str):
        assert result[0] == "Windows audio meter unavailable", result
    else:
        assert 0 <= result[0] <= 1



def test_overlapping_clips_are_discarded_and_route_change_cancels_the_first():
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    sent, decoded = [], []

    def slow_transcription(pcm, rate, *, cancel_event, **kw):
        decoded.append(pcm)
        started.set()
        try:
            assert release.wait(2)
            assert cancel_event.is_set()
            return pl.PassiveRecognition("Paste this")
        finally:
            finished.set()

    listener = _test_listener(slow_transcription, sent)
    observed = listener._generation
    listener._dispatch_candidate(b"first", 16000, observed_generation=observed)
    try:
        assert started.wait(1)
        listener._dispatch_candidate(b"overlap", 16000, observed_generation=observed)
        assert listener.snapshot()["recentEvents"][0]["reason"] == "Busy checking prior phrase"
        listener.reconfigure(route="local-whisper")
        assert listener._stt_cancel.is_set()
    finally:
        release.set()
    assert finished.wait(2)
    end = time.monotonic() + 1
    while listener._stt_active and time.monotonic() < end:
        time.sleep(.001)
    assert not listener._stt_active
    listener._dispatch_candidate(b"expired clip", 16000, observed_generation=observed)
    assert not listener._stt_active and decoded == [b"first"] and not sent
