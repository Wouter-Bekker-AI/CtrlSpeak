"""Always-on passive wake-phrase listener with cooperative PortAudio yield.

Stage 1 (`IsolatedPhraseGate`) runs pure-Python acoustic endpointing (<1% CPU)
with pre-roll, monologue pre-silence guard, min duration filter, and an adaptive
max speech ceiling so normal sentences/calls are dropped BEFORE calling STT.

PortAudio single-owner safety (v0.7.1 invariant):
- Acquires PyAudio strictly via `host._managed_pyaudio(blocking=False)` with
  short 20-25 ms reads.
- Watches `host._passive_yield_event` before and after every chunk read and
  releases the stream + `_pyaudio_session_lock` in <30 ms whenever Hold-Ctrl,
  Hands-Free, Live dictation, Voice Commands, device scan, sleep-resume, or
  shutdown requests PortAudio.
- Never sets `is_transcription_busy() == True` and never opens a second
  `PyAudio()` instance.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import wave

from utils.freefall.vad import rms_dbfs
from utils.playback_guard import PlaybackGuard
from utils.key_phrases import (
    DEFAULT_KEY_PHRASES,
    SUPPORTED_FEEDBACK_MODES,
    SUPPORTED_MATCH_MODES,
    SUPPORTED_ROUTES,
    SUPPORTED_SENSITIVITIES,
    TIER_LABELS,
    explain_match,
    inject_target,
    max_speech_ms_for_phrases,
)


logger = logging.getLogger(__name__)

PREFERRED_RATE = 16000
PREFERRED_CHUNK_FRAMES = 320  # 20 ms @ 16 kHz -> <25 ms cooperative yield
FALLBACK_RATE = 44100
FALLBACK_CHUNK_FRAMES = 1024  # 23.2 ms @ 44.1 kHz
PRE_ROLL_MS = 250
START_CONFIRM_MS = 60
REFRACTORY_COOLDOWN_S = 0.9
RESUME_SETTLE_S = 0.25
CUE_SUPPRESS_S = 0.40
MAX_RECENT_EVENTS = 10

_TINY_PROVIDERS = frozenset({"nova-tiny-whisper", "gateway-tiny"})

SENSITIVITY_PRESETS: dict[str, dict[str, float | int]] = {
    "snappy": {
        "pre_silence_ms": 400,
        "hangover_ms": 280,
        "margin_db": 11.0,
        "min_db": -45.0,
        "min_speech_ms": 160,
        "noise_escape_ms": 550,
        "oversized_reset_ms": 550,
    },
    "balanced": {
        "pre_silence_ms": 550,
        "hangover_ms": 350,
        "margin_db": 12.0,
        "min_db": -45.0,
        "min_speech_ms": 180,
        "noise_escape_ms": 600,
        "oversized_reset_ms": 650,
    },
    "strict_noisy": {
        "pre_silence_ms": 750,
        "hangover_ms": 420,
        "margin_db": 15.0,
        "min_db": -42.0,
        "min_speech_ms": 200,
        "noise_escape_ms": 600,
        "oversized_reset_ms": 750,
    },
}


# ---------------- Stage-1 Acoustic Gate ----------------

@dataclass(frozen=True)
class GateEvent:
    kind: str  # "candidate" | "discarded"
    pcm: bytes = b""
    duration_ms: float = 0.0
    voiced_ms: float = 0.0
    reason: str = ""


class IsolatedPhraseGate:
    """Two-stage acoustic gate enforcing spoken isolation before STT."""

    def __init__(
        self,
        *,
        rate: int = PREFERRED_RATE,
        sensitivity: str = "balanced",
        max_speech_ms: int = 1750,
        pre_roll_ms: int = PRE_ROLL_MS,
        start_ms: int = START_CONFIRM_MS,
        noise_db: float = -60.0,
        noise_escape_db: float = 10.0,
        noise_steady_db: float = 6.0,
    ) -> None:
        self.rate = max(8000, int(rate))
        self.pre_roll_ms = max(0, int(pre_roll_ms))
        self.start_ms = max(20, int(start_ms))
        self.noise_db = float(noise_db)
        self.noise_escape_db = float(noise_escape_db)
        self.noise_steady_db = float(noise_steady_db)
        self.sensitivity = "balanced"
        self.pre_silence_ms = 550
        self.hangover_ms = 350
        self.margin_db = 12.0
        self.min_db = -45.0
        self.min_speech_ms = 180
        self.noise_escape_ms = 600
        self.oversized_reset_ms = 650
        self.max_speech_ms = max(1500, min(2800, int(max_speech_ms)))
        self.apply_preset(sensitivity)

        self._pre: deque[bytes] = deque()
        self._pre_samples = 0
        self._pre_silence_samples = 0
        self._pre_silence_ready = False
        self._voiced_onset_samples = 0
        self._active = False
        self._buf = bytearray()
        self._utterance_samples = 0
        self._voiced_total_samples = 0
        self._speech_span_samples = 0
        self._silent_samples = 0
        self._steady_samples = 0
        self._steady_lo = 0.0
        self._steady_hi = 0.0
        self._peak_db = -120.0
        self._oversized = False
        self._oversized_silent_samples = 0
        self._suppressed_until = 0.0

    def apply_preset(self, sensitivity: str, *, max_speech_ms: int | None = None) -> None:
        key = sensitivity if sensitivity in SENSITIVITY_PRESETS else "balanced"
        preset = SENSITIVITY_PRESETS[key]
        self.sensitivity = key
        self.pre_silence_ms = int(preset["pre_silence_ms"])
        self.hangover_ms = int(preset["hangover_ms"])
        self.margin_db = float(preset["margin_db"])
        self.min_db = float(preset["min_db"])
        self.min_speech_ms = int(preset["min_speech_ms"])
        self.noise_escape_ms = int(preset["noise_escape_ms"])
        self.oversized_reset_ms = int(preset["oversized_reset_ms"])
        if max_speech_ms is not None:
            self.max_speech_ms = max(1500, min(2800, int(max_speech_ms)))

    def suppress_until(self, monotonic_deadline: float) -> None:
        if monotonic_deadline > self._suppressed_until:
            self._suppressed_until = monotonic_deadline
        self.reset(keep_noise_floor=True)

    def reset(self, *, keep_noise_floor: bool = True) -> None:
        self._pre.clear()
        self._pre_samples = 0
        self._pre_silence_samples = 0
        self._pre_silence_ready = False
        self._voiced_onset_samples = 0
        self._active = False
        self._buf = bytearray()
        self._utterance_samples = 0
        self._voiced_total_samples = 0
        self._speech_span_samples = 0
        self._silent_samples = 0
        self._steady_samples = 0
        self._steady_lo = 0.0
        self._steady_hi = 0.0
        self._peak_db = -120.0
        self._oversized = False
        self._oversized_silent_samples = 0
        if not keep_noise_floor:
            self.noise_db = -60.0

    def _append_pre_roll(self, pcm: bytes, samples: int) -> None:
        self._pre.append(pcm)
        self._pre_samples += samples
        max_samples = (self.rate * (self.pre_roll_ms + self.start_ms)) // 1000
        # Keep the newest chunks covering pre_roll_ms before onset plus start_ms.
        while len(self._pre) > 1 and (self._pre_samples - (len(self._pre[0]) // 2)) >= max_samples:
            dropped = self._pre.popleft()
            self._pre_samples -= len(dropped) // 2

    def _update_steady(self, db: float, voiced: bool, samples: int) -> None:
        if not voiced:
            return
        if db > self._peak_db - self.noise_escape_db:
            self._steady_samples = 0
            return
        lo, hi = min(self._steady_lo, db), max(self._steady_hi, db)
        if self._steady_samples and hi - lo <= self.noise_steady_db:
            self._steady_lo, self._steady_hi = lo, hi
            self._steady_samples += samples
        else:
            self._steady_lo = self._steady_hi = db
            self._steady_samples = samples

    def _latch_oversized(self) -> None:
        self._active = False
        self._buf = bytearray()
        self._pre.clear()
        self._pre_samples = 0
        self._voiced_onset_samples = 0
        self._pre_silence_samples = 0
        self._pre_silence_ready = False
        self._peak_db = -120.0
        self._steady_samples = 0
        self._oversized = True
        self._oversized_silent_samples = 0

    def feed(self, pcm: bytes, *, now: float | None = None) -> list[GateEvent]:
        if not pcm:
            return []
        samples = len(pcm) // 2
        if samples <= 0:
            return []

        current_time = time.monotonic() if now is None else now
        if current_time < self._suppressed_until:
            return []

        db = rms_dbfs(pcm)
        voiced = db > max(self.min_db, self.noise_db + self.margin_db)

        # Latch state after oversized speech or monologue violation: ignore all
        # speech until >= oversized_reset_ms of continuous silence has elapsed.
        if self._oversized:
            if voiced:
                self._oversized_silent_samples = 0
            else:
                self.noise_db = 0.95 * self.noise_db + 0.05 * db
                self._oversized_silent_samples += samples
                self._append_pre_roll(pcm, samples)
                if self._oversized_silent_samples * 1000 >= self.oversized_reset_ms * self.rate:
                    self._oversized = False
                    self._pre_silence_samples = self._oversized_silent_samples
                    self._pre_silence_ready = (
                        self._pre_silence_samples * 1000 >= self.pre_silence_ms * self.rate
                    )
            return []

        if not self._active:
            self._append_pre_roll(pcm, samples)
            if not voiced:
                self.noise_db = 0.95 * self.noise_db + 0.05 * db
                if self._voiced_onset_samples > 0:
                    # A transient burst below start_ms breaks prior clean silence.
                    self._voiced_onset_samples = 0
                    self._peak_db = -120.0
                    self._pre_silence_samples = samples
                    self._pre_silence_ready = (
                        self._pre_silence_samples * 1000 >= self.pre_silence_ms * self.rate
                    )
                else:
                    self._pre_silence_samples += samples
                    if self._pre_silence_samples * 1000 >= self.pre_silence_ms * self.rate:
                        self._pre_silence_ready = True
                return []

            self._voiced_onset_samples += samples
            self._peak_db = max(self._peak_db, db)
            if self._voiced_onset_samples * 1000 >= self.start_ms * self.rate:
                if not self._pre_silence_ready:
                    # Speech started without sufficient preceding silence (monologue guard).
                    self._latch_oversized()
                    return [GateEvent("discarded", reason="no_pre_silence")]
                self._active = True
                self._silent_samples = 0
                self._steady_samples = 0
                self._buf = bytearray(b"".join(self._pre))
                self._utterance_samples = self._voiced_onset_samples
                self._voiced_total_samples = self._voiced_onset_samples
                self._speech_span_samples = self._voiced_onset_samples
            return []

        # Active utterance capture
        self._buf.extend(pcm)
        self._utterance_samples += samples
        if voiced:
            self._peak_db = max(self._peak_db, db)
            self._voiced_total_samples += samples
            self._speech_span_samples = self._utterance_samples
            self._silent_samples = 0
        else:
            self._silent_samples += samples
        self._update_steady(db, voiced, samples)

        # Adaptive max speech ceiling: drop long sentences immediately BEFORE STT!
        if self._speech_span_samples * 1000 > self.max_speech_ms * self.rate:
            duration_ms = round((self._speech_span_samples * 1000.0) / self.rate, 1)
            voiced_ms = round((self._voiced_total_samples * 1000.0) / self.rate, 1)
            self._latch_oversized()
            return [
                GateEvent(
                    "discarded",
                    duration_ms=duration_ms,
                    voiced_ms=voiced_ms,
                    reason="oversized_speech",
                )
            ]

        escaped = (
            self.noise_escape_ms > 0
            and self._steady_samples * 1000 >= self.noise_escape_ms * self.rate
        )
        if escaped:
            self.noise_db = max(self.noise_db, self._steady_hi)

        if self._silent_samples * 1000 >= self.hangover_ms * self.rate or escaped:
            pcm_out = bytes(self._buf)
            voiced_ms = round((self._voiced_total_samples * 1000.0) / self.rate, 1)
            duration_ms = round((self._speech_span_samples * 1000.0) / self.rate, 1)
            too_short = self._voiced_total_samples * 1000 < self.min_speech_ms * self.rate
            self.reset(keep_noise_floor=True)
            if too_short:
                return [
                    GateEvent(
                        "discarded",
                        duration_ms=duration_ms,
                        voiced_ms=voiced_ms,
                        reason="too_short",
                    )
                ]
            return [
                GateEvent(
                    "candidate",
                    pcm=pcm_out,
                    duration_ms=duration_ms,
                    voiced_ms=voiced_ms,
                    reason="endpointed",
                )
            ]

        return []


# ---------------- Stage-2 Recognition & Route Readiness ----------------

@dataclass(frozen=True)
class PassiveRouteStatus:
    ready: bool
    route: str
    notice: str


@dataclass(frozen=True)
class PassiveRecognition:
    text: str | None
    provider: str = ""
    rejected_reason: str = ""


def _resolve_openai_key() -> str | None:
    from utils import credential_store
    from utils.transcription_backend import get_session_openai_api_key

    key = get_session_openai_api_key()
    if key:
        return key
    try:
        return credential_store.load_openai_api_key()
    except credential_store.CredentialStorageError:
        return None


def check_route_readiness(
    route: str,
    *,
    backend_config: Any | None = None,
    has_openai_key: bool | None = None,
    local_model_ready: bool | None = None,
) -> PassiveRouteStatus:
    """Inspect whether the selected Stage-2 passive recognition route can run."""
    selected = route if route in SUPPORTED_ROUTES else "ubuntu-gpu-openai"
    if backend_config is None:
        from utils.transcription_backend import get_runtime_backend_config

        backend_config = get_runtime_backend_config()

    if selected == "local-whisper":
        if local_model_ready is None:
            try:
                from utils import models

                model_name = models.get_current_model_name()
                local_model_ready = models.model_files_present(models.model_store_path_for(model_name))
            except Exception:
                local_model_ready = False
        if local_model_ready:
            return PassiveRouteStatus(
                True,
                selected,
                "100% offline using your local embedded faster-whisper model.",
            )
        return PassiveRouteStatus(
            False,
            selected,
            "Download a local speech model in System, or switch to a Remote API route.",
        )

    if getattr(backend_config, "backend", "bundled") != "api":
        return PassiveRouteStatus(
            False,
            selected,
            "Remote API gateway is inactive. Switch to Local Embedded Whisper or enable Remote API.",
        )

    if selected == "ubuntu-gpu-openai":
        key_ok = bool(_resolve_openai_key()) if has_openai_key is None else bool(has_openai_key)
        if key_ok:
            return PassiveRouteStatus(
                True,
                selected,
                "Ubuntu GPU preferred with OpenAI fallback (tiny model excluded).",
            )
        return PassiveRouteStatus(
            True,
            selected,
            "Ubuntu GPU active (tiny model excluded). Add an OpenAI key in Transcription for cloud fallback.",
        )

    if selected == "ubuntu-gpu-only":
        return PassiveRouteStatus(
            True,
            selected,
            "Private LAN Ubuntu GPU only (zero OpenAI usage).",
        )

    return PassiveRouteStatus(
        True,
        selected,
        "Private LAN Free: Ubuntu GPU then Gateway Tiny (zero OpenAI usage).",
    )


def _write_temp_wav(pcm: bytes, rate: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes(pcm)
    return path


def transcribe_passive_clip(
    pcm: bytes,
    rate: int,
    *,
    route: str = "ubuntu-gpu-openai",
    phrases: Sequence[Mapping[str, Any]] = (),
    cancel_event: threading.Event | None = None,
    backend_config: Any | None = None,
    client_factory: Callable[..., Any] | None = None,
    openai_key_provider: Callable[[], str | None] | None = None,
    local_transcriber_provider: Callable[[], Any] | None = None,
) -> PassiveRecognition:
    """Transcribe one short endpointed PCM16 clip via the configured Stage-2 route."""
    from utils.config_paths import cleanup_recording_file, create_recording_file_path
    from utils.request_control import request_control
    from utils.transcription_backend import (
        ApiBackendError,
        ApiTranscriptionClient,
        get_runtime_backend_config,
    )

    selected = route if route in SUPPORTED_ROUTES else "ubuntu-gpu-openai"
    if not pcm:
        return PassiveRecognition(None, rejected_reason="empty_audio")

    wav_path = create_recording_file_path()
    try:
        _write_temp_wav(pcm, rate, wav_path)

        if selected == "local-whisper":
            if local_transcriber_provider is not None:
                model = local_transcriber_provider()
            else:
                from utils import models

                model = models.initialize_transcriber(
                    allow_client=True,
                    interactive=False,
                )
            if model is None:
                return PassiveRecognition(None, provider="local-whisper", rejected_reason="local_model_unavailable")
            enabled_terms = [
                str(item.get("phrase") or "").strip()
                for item in phrases
                if isinstance(item, Mapping) and item.get("enabled", True) and item.get("phrase")
            ]
            prompt = ", ".join(enabled_terms[:24])
            decode_kwargs: dict[str, Any] = {
                "beam_size": 1,
                "vad_filter": False,
                "temperature": 0.0,
                "task": "transcribe",
                "condition_on_previous_text": False,
            }
            if prompt:
                decode_kwargs["initial_prompt"] = prompt
            segments, _info = model.transcribe(str(wav_path), **decode_kwargs)
            parts = [str(getattr(seg, "text", "") or "").strip() for seg in segments]
            text = " ".join(p for p in parts if p).strip()
            return PassiveRecognition(text or None, provider="local-whisper")

        config = backend_config or get_runtime_backend_config()
        if getattr(config, "backend", "bundled") != "api":
            return PassiveRecognition(None, rejected_reason="api_backend_inactive")

        strategy_map = {
            "ubuntu-gpu-openai": "ubuntu-gpu-preferred",
            "ubuntu-gpu-only": "ubuntu-gpu-only",
            "private-lan-free": "private-first",
        }
        passive_config = replace(
            config,
            provider_strategy=strategy_map[selected],
            gpu_cleanup_enabled=False,
            gpu_cleanup_preserve_formatting=False,
            feedback_capture_method="disabled",
        )
        if selected == "ubuntu-gpu-openai":
            key_fn = openai_key_provider or _resolve_openai_key
            # Pass "" if absent so ApiTranscriptionClient does not implicitly
            # pick up a stale session key different from the provider.
            api_key = key_fn() or ""
        else:
            # Hard zero-OpenAI guarantee for LAN-only routes: explicit "" strips
            # X-CtrlSpeak-OpenAI-Key even when a session OpenAI key is loaded.
            api_key = ""

        factory = client_factory or ApiTranscriptionClient
        client = factory(passive_config, timeout_seconds=12.0, openai_api_key=api_key)
        cancel = cancel_event or threading.Event()
        try:
            with request_control(cancel):
                result = client.transcribe(wav_path)
        except ApiBackendError as exc:
            return PassiveRecognition(None, rejected_reason=exc.category or "api_error")

        metadata = dict(result.metadata or {})
        provider_used = str(metadata.get("provider_used") or "").strip().lower()

        if selected == "ubuntu-gpu-openai" and provider_used in _TINY_PROVIDERS:
            return PassiveRecognition(
                None,
                provider=provider_used,
                rejected_reason="tiny_provider_rejected",
            )
        if selected == "ubuntu-gpu-only" and provider_used in (_TINY_PROVIDERS | {"openai-gpt-transcribe"}):
            return PassiveRecognition(
                None,
                provider=provider_used,
                rejected_reason="provider_not_allowed",
            )
        if selected == "private-lan-free" and provider_used == "openai-gpt-transcribe":
            return PassiveRecognition(
                None,
                provider=provider_used,
                rejected_reason="openai_provider_rejected",
            )

        raw = (result.raw_text or result.text or "").strip()
        return PassiveRecognition(raw or None, provider=provider_used)
    finally:
        cleanup_recording_file(wav_path)


# ---------------- Cooperative Passive Listener Service ----------------

class PassivePhraseListener:
    """Background passive listener with <30 ms cooperative PortAudio handoff."""

    def __init__(
        self,
        *,
        pyaudio_context: Callable[..., Any],
        yield_event: threading.Event,
        is_busy: Callable[[], bool],
        is_client_enabled: Callable[[], bool],
        resolve_device_index: Callable[[Any], int | None] | None = None,
        transcribe_fn: Callable[..., PassiveRecognition] | None = None,
        inject_fn: Callable[..., Any] | None = None,
        action_handler: Callable[[str], bool] | None = None,
        sending_event_provider: Callable[[], Any | None] | None = None,
        feedback_fn: Callable[[str, str, str], None] | None = None,
        route_check_fn: Callable[[str], PassiveRouteStatus] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        cooldown_s: float = REFRACTORY_COOLDOWN_S,
        resume_settle_s: float = RESUME_SETTLE_S,
        playback_guard: PlaybackGuard | None = None,
        input_destination: Callable[[], object] | None = None,
    ) -> None:
        self._pyaudio_context = pyaudio_context
        self._yield_event = yield_event
        self._is_busy = is_busy
        self._is_client_enabled = is_client_enabled
        self._resolve_device_index = resolve_device_index
        self._transcribe_fn = transcribe_fn or transcribe_passive_clip
        self._inject_fn = inject_fn or inject_target
        self._action_handler = action_handler
        self._sending_event_provider = sending_event_provider
        self._feedback_fn = feedback_fn
        self._route_check_fn = route_check_fn or check_route_readiness
        self._clock = clock
        self._sleep = sleep_fn
        self._cooldown_s = max(0.0, float(cooldown_s))
        self._resume_settle_s = max(0.0, float(resume_settle_s))

        self._lock = threading.RLock()
        self._enabled = False
        self._route = "ubuntu-gpu-openai"
        self._match_mode = "balanced"
        self._sensitivity = "balanced"
        self._feedback = "tick"
        self._phrases: list[dict[str, Any]] = [dict(p) for p in DEFAULT_KEY_PHRASES]

        self._runtime_state = "off"
        self._runtime_label = "Off"
        self._route_ready = True
        self._route_notice = ""
        self._discarded_count = 0
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_EVENTS)
        self._last_trigger_by_id: dict[str, float] = {}
        self._suppressed_until = 0.0

        self._gate = IsolatedPhraseGate(
            rate=PREFERRED_RATE,
            sensitivity=self._sensitivity,
            max_speech_ms=max_speech_ms_for_phrases(self._phrases),
        )
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._holding_pyaudio = threading.Event()
        self._pyaudio_released = threading.Event()
        self._pyaudio_released.set()
        self._playback = playback_guard or PlaybackGuard()
        self._pause_for_playback = False
        self._input_destination = input_destination
        self._worker: threading.Thread | None = None
        self._stt_lock = threading.Lock()
        self._stt_active = False
        self._stt_cancel: threading.Event | None = None
        self._generation = 0

    def reconfigure(
        self,
        *,
        enabled: bool | None = None,
        route: str | None = None,
        match_mode: str | None = None,
        sensitivity: str | None = None,
        feedback: str | None = None,
        phrases: Sequence[Mapping[str, Any]] | None = None,
        pause_for_playback: bool | None = None,
    ) -> None:
        should_run = False
        with self._lock:
            previous = (self._enabled, self._route, self._match_mode, self._sensitivity, self._phrases,
                        self._pause_for_playback)
            if pause_for_playback is not None:
                self._pause_for_playback = bool(pause_for_playback)
            if enabled is not None:
                self._enabled = bool(enabled)
            if route is not None and route in SUPPORTED_ROUTES:
                self._route = route
            if match_mode is not None and match_mode in SUPPORTED_MATCH_MODES:
                self._match_mode = match_mode
            if sensitivity is not None and sensitivity in SUPPORTED_SENSITIVITIES:
                self._sensitivity = sensitivity
            if feedback is not None and feedback in SUPPORTED_FEEDBACK_MODES:
                self._feedback = feedback
            if phrases is not None:
                self._phrases = [dict(item) for item in phrases]
            if previous != (self._enabled, self._route, self._match_mode, self._sensitivity, self._phrases,
                            self._pause_for_playback):
                # Discard in-flight recognition and pre-roll when the destination,
                # allowed route, matching rules or active phrases have changed.
                self._generation += 1
                if self._stt_cancel:
                    self._stt_cancel.set()
                self._gate.reset()
            self._gate.apply_preset(
                self._sensitivity,
                max_speech_ms=max_speech_ms_for_phrases(self._phrases),
            )
            self._refresh_route_status_locked()
            if not self._enabled:
                self._runtime_state = "off"
                self._runtime_label = "Off"
            should_run = self._enabled
            self._wake_event.set()
        if should_run:
            self.start()
        else:
            self.stop()

    def _refresh_route_status_locked(self) -> PassiveRouteStatus:
        try:
            status = self._route_check_fn(self._route)
        except Exception:
            status = PassiveRouteStatus(False, self._route, "Recognition route check failed.")
        self._route_ready = bool(status.ready)
        self._route_notice = str(status.notice)
        return status

    def refresh_route_status(self) -> PassiveRouteStatus:
        with self._lock:
            return self._refresh_route_status_locked()

    def start(self) -> None:
        with self._lock:
            if not self._enabled:
                return
            if self._pause_for_playback:
                self._playback.start()
            else:
                self._playback.stop()
            if self._worker is not None and self._worker.is_alive():
                self._wake_event.set()
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._generation += 1
            worker = threading.Thread(
                target=self._run_loop,
                name="CtrlSpeakPassiveWake",
                daemon=True,
            )
            self._worker = worker
            worker.start()

    def stop(self, timeout: float = 1.5) -> bool:
        self.notify_yield()
        with self._lock:
            self._stop_event.set()
            self._playback.stop()
            self._wake_event.set()
            worker = self._worker
            self._runtime_state = "off"
            self._runtime_label = "Off"
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=max(0.0, float(timeout)))
            alive = worker.is_alive()
            if not alive:
                with self._lock:
                    if self._worker is worker:
                        self._worker = None
            return not alive
        return True

    def notify_yield(self) -> None:
        """Called synchronously when foreground capture/sleep/shutdown begins."""
        with self._lock:
            self._generation += 1
            cancel = self._stt_cancel
        if cancel is not None:
            cancel.set()
        self._wake_event.set()

    def wait_until_released(self, timeout: float = 0.25) -> bool:
        """Wait bounded time for the passive loop to release `_pyaudio_session_lock`."""
        return self._pyaudio_released.wait(timeout=max(0.0, float(timeout)))

    def is_holding_pyaudio(self) -> bool:
        return self._holding_pyaudio.is_set()

    def suppress_for(self, seconds: float = CUE_SUPPRESS_S) -> None:
        deadline = self._clock() + max(0.0, float(seconds))
        with self._lock:
            if deadline > self._suppressed_until:
                self._suppressed_until = deadline
            self._gate.suppress_until(deadline)

    def record_event(
        self,
        *,
        phrase: str = "",
        target: str = "",
        target_label: str = "",
        tier: str = "",
        source: str = "passive",
        outcome: str = "triggered",
        reason: str = "",
        count_discarded: bool = False,
    ) -> None:
        """Append one privacy-safe event (never stores raw unrecognized transcripts)."""
        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "phrase": str(phrase or ""),
            "target": str(target or ""),
            "targetLabel": str(target_label or ""),
            "tier": str(tier or ""),
            "tierLabel": TIER_LABELS.get(tier, ""),
            "source": str(source or "passive"),
            "outcome": str(outcome or "discarded"),
            "reason": str(reason or ""),
        }
        with self._lock:
            if count_discarded:
                self._discarded_count += 1
            self._recent_events.appendleft(entry)

    def clear_events(self) -> None:
        with self._lock:
            self._discarded_count = 0
            self._recent_events.clear()

    def _playback_pause(self):
        if self._pause_for_playback:
            state = self._playback.state()
            if state == "playing":
                return "paused_playback", "Paused · Playback"
            if state != "quiet":
                return "paused_meter", "Paused · Output unavailable"
        return None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if not self._enabled:
                state, label = "off", "Off"
            elif not self._is_client_enabled():
                state, label = "paused_client_off", "Paused · Shortcuts off"
            elif self._is_busy() or self._yield_event.is_set():
                state, label = "paused_dictating", "Paused · Dictating"
            elif pause := self._playback_pause():
                state, label = pause
            elif not self._route_ready:
                state, label = "unavailable", "Route unavailable"
            else:
                state, label = self._runtime_state, self._runtime_label
                if state == "off":
                    state, label = "armed", "Armed"
            return {
                "runtimeState": state,
                "runtimeLabel": label,
                "routeReady": self._route_ready,
                "routeNotice": self._route_notice,
                "discardedCount": self._discarded_count,
                "recentEvents": [dict(ev) for ev in self._recent_events],
            }

    def _should_yield(self) -> bool:
        with self._lock:
            inactive = (
                not self._enabled
                or self._playback_pause() is not None
                or not self._route_ready
                or not any(p.get("enabled", True) for p in self._phrases)
            )
        return (
            inactive
            or self._stop_event.is_set()
            or self._yield_event.is_set()
            or self._is_busy()
            or not self._is_client_enabled()
        )

    def _set_runtime(self, state: str, label: str) -> None:
        with self._lock:
            self._runtime_state = state
            self._runtime_label = label

    def _open_stream(self, pa_instance: Any) -> tuple[Any, int, int]:
        import pyaudio

        preferred_index = self._resolve_device_index(pa_instance) if self._resolve_device_index else None
        attempts = [
            (PREFERRED_RATE, PREFERRED_CHUNK_FRAMES, preferred_index),
            (FALLBACK_RATE, FALLBACK_CHUNK_FRAMES, preferred_index),
        ]
        if preferred_index is not None:
            attempts.append((PREFERRED_RATE, PREFERRED_CHUNK_FRAMES, None))
            attempts.append((FALLBACK_RATE, FALLBACK_CHUNK_FRAMES, None))
        last_err: Exception | None = None
        for rate, frames, dev_index in attempts:
            kwargs: dict[str, Any] = {
                "format": pyaudio.paInt16,
                "channels": 1,
                "rate": rate,
                "input": True,
                "frames_per_buffer": frames,
            }
            if dev_index is not None:
                kwargs["input_device_index"] = dev_index
            try:
                stream = pa_instance.open(**kwargs)
                return stream, rate, frames
            except Exception as exc:
                last_err = exc
        raise last_err or RuntimeError("Could not open passive microphone stream")

    def _run_loop(self) -> None:
        was_yielded = False
        paused_for_output = False
        while not self._stop_event.is_set():
            pause = self._playback_pause()
            if pause:
                if not paused_for_output:
                    self.notify_yield()
                    paused_for_output = True
                self._set_runtime(*pause)
                was_yielded = True
                self._sleep(.05)
                continue
            paused_for_output = False
            with self._lock:
                enabled = self._enabled
                has_phrases = any(p.get("enabled", True) for p in self._phrases)
                route_status = self._refresh_route_status_locked()
            if not enabled:
                self._set_runtime("off", "Off")
                return
            if not self._is_client_enabled():
                self._set_runtime("paused_client_off", "Paused · Shortcuts off")
                was_yielded = True
                self._sleep(0.10)
                continue
            if self._yield_event.is_set() or self._is_busy():
                self._set_runtime("paused_dictating", "Paused · Dictating")
                was_yielded = True
                self._sleep(0.05)
                continue
            if not route_status.ready:
                self._set_runtime("unavailable", "Route unavailable")
                self._sleep(0.50)
                continue
            if not has_phrases:
                self._set_runtime("off", "No active phrases")
                self._sleep(0.25)
                continue

            if was_yielded:
                was_yielded = False
                if self._resume_settle_s > 0:
                    deadline = self._clock() + self._resume_settle_s
                    while self._clock() < deadline:
                        if self._should_yield():
                            was_yielded = True
                            break
                        self._sleep(0.03)
                    if was_yielded or self._should_yield():
                        continue

            try:
                with self._pyaudio_context(blocking=False) as pa_instance:
                    if pa_instance is None:
                        self._set_runtime("paused_dictating", "Paused · Dictating")
                        was_yielded = True
                        self._sleep(0.05)
                        continue
                    self._pyaudio_released.clear()
                    self._holding_pyaudio.set()
                    stream = None
                    try:
                        if self._should_yield():
                            was_yielded = True
                            continue
                        stream, actual_rate, chunk_frames = self._open_stream(pa_instance)
                        with self._lock:
                            self._gate = IsolatedPhraseGate(
                                rate=actual_rate,
                                sensitivity=self._sensitivity,
                                max_speech_ms=max_speech_ms_for_phrases(self._phrases),
                            )
                            if self._suppressed_until > 0:
                                self._gate.suppress_until(self._suppressed_until)
                        self._set_runtime("armed", "Armed")
                        while not self._should_yield():
                            try:
                                chunk = stream.read(chunk_frames, exception_on_overflow=False)
                            except TypeError:
                                chunk = stream.read(chunk_frames)
                            if self._should_yield():
                                was_yielded = True
                                break
                            with self._lock:
                                generation = self._generation
                                events = self._gate.feed(chunk, now=self._clock())
                            for event in events:
                                if event.kind == "discarded":
                                    self._handle_discarded(event.reason)
                                elif event.kind == "candidate":
                                    self._dispatch_candidate(event.pcm, actual_rate, observed_generation=generation)
                        if self._yield_event.is_set() or self._is_busy():
                            was_yielded = True
                    finally:
                        if stream is not None:
                            try:
                                stream.stop_stream()
                                stream.close()
                            except Exception:
                                logger.debug("Passive stream close failed", exc_info=True)
                        self._holding_pyaudio.clear()
            except Exception:
                logger.warning("Passive wake listener encountered an audio error; retrying", exc_info=True)
                self._set_runtime("error", "Audio unavailable")
                self._sleep(0.50)
            finally:
                self._holding_pyaudio.clear()
                self._pyaudio_released.set()

    def _handle_discarded(self, reason: str) -> None:
        labels = {
            "oversized_speech": "Long speech ignored",
            "too_short": "Short noise ignored",
            "no_pre_silence": "Mid-speech ignored",
        }
        self.record_event(
            source="passive",
            outcome="discarded",
            reason=labels.get(reason, reason),
            count_discarded=True,
        )

    def _dispatch_candidate(self, pcm: bytes, rate: int, *, observed_generation=None) -> None:
        """Hand one short endpointed clip to a single non-overlapping Stage-2 worker."""
        with self._stt_lock:
            if self._stt_active:
                self.record_event(
                    source="passive",
                    outcome="discarded",
                    reason="Busy checking prior phrase",
                    count_discarded=True,
                )
                return
            cancel = threading.Event()
            with self._lock:
                if observed_generation is not None and observed_generation != self._generation:
                    return
                self._stt_active = True
                self._stt_cancel = cancel
                generation = self._generation
                route = self._route
                match_mode = self._match_mode
                feedback = self._feedback
                phrases = [dict(p) for p in self._phrases]

        def work() -> None:
            try:
                self._process_candidate(
                    pcm,
                    rate,
                    generation=generation,
                    cancel=cancel,
                    route=route,
                    match_mode=match_mode,
                    feedback=feedback,
                    phrases=phrases,
                )
            finally:
                with self._stt_lock:
                    self._stt_active = False
                with self._lock:
                    if self._stt_cancel is cancel:
                        self._stt_cancel = None

        threading.Thread(target=work, name="CtrlSpeakPassiveSTT", daemon=True).start()

    def _process_candidate(
        self,
        pcm: bytes,
        rate: int,
        *,
        generation: int,
        cancel: threading.Event,
        route: str,
        match_mode: str,
        feedback: str,
        phrases: list[dict[str, Any]],
    ) -> None:
        def current():
            return (not cancel.is_set() and generation == self._generation
                    and self._enabled and not self._should_yield())

        if not current():
            return
        destination = self._input_destination() if self._input_destination else None
        if not current():
            return
        try:
            recognition = self._transcribe_fn(
                pcm,
                rate,
                route=route,
                phrases=phrases,
                cancel_event=cancel,
            )
        except Exception:
            # Provider exceptions may include audio-derived text or URLs.
            if current():
                self.record_event(source="passive", outcome="discarded", reason="Recognition failed",
                                  count_discarded=True)
            return
        # Re-check yield/generation after network/local STT completes so a late
        # reply NEVER injects keys after the user pressed Hold-Ctrl or stopped.
        with self._lock:
            stale = (generation != self._generation) or not self._enabled
        if stale or cancel.is_set() or self._should_yield():
            return

        if not recognition.text:
            reason = recognition.rejected_reason or "no_speech"
            label_map = {
                "tiny_provider_rejected": "Tiny fallback ignored",
                "provider_not_allowed": "Route policy skipped",
                "openai_provider_rejected": "OpenAI route blocked",
                "no_speech": "No speech recognized",
            }
            self.record_event(
                source="passive",
                outcome="discarded",
                reason=label_map.get(reason, "Recognition unavailable"),
                count_discarded=True,
            )
            return

        match = explain_match(recognition.text, phrases, match_mode=match_mode)
        if not match.matched:
            self.record_event(
                source="passive",
                outcome="discarded",
                reason=match.summary,
                count_discarded=True,
            )
            return

        needs_destination = (not match.target.startswith("action:")
                             or match.target in ("action:scroll_up", "action:scroll_down"))

        def may_dispatch():
            if not current():
                return False
            if needs_destination and self._input_destination:
                return destination is not None and destination == self._input_destination() and current()
            return True

        if not may_dispatch():
            self.record_event(source="passive", outcome="blocked", reason="Focus or listener changed")
            return
        now = self._clock()
        with self._lock:
            last_fired = self._last_trigger_by_id.get(match.entry_id, -1e9)
            if now - last_fired < self._cooldown_s:
                self.record_event(
                    phrase=match.phrase,
                    target=match.target,
                    target_label=match.target_label,
                    tier=match.tier,
                    source="passive",
                    outcome="blocked",
                    reason="Cooldown",
                )
                return

        # Suppress mic immediately before cue/injection so feedback never loops.
        self.suppress_for(CUE_SUPPRESS_S)
        sending_event = self._sending_event_provider() if self._sending_event_provider else None
        result = self._inject_fn(
            match.target,
            action_handler=self._action_handler,
            sending_event=sending_event,
            valid=may_dispatch,
        )
        if result.ok:
            with self._lock:
                self._last_trigger_by_id[match.entry_id] = self._clock()
            if self._feedback_fn is not None and feedback != "silent":
                try:
                    self._feedback_fn(feedback, match.phrase, match.target_label)
                except Exception:
                    logger.debug("Key-phrase feedback delivery failed", exc_info=True)
            self.record_event(
                phrase=match.phrase,
                target=match.target,
                target_label=match.target_label,
                tier=match.tier,
                source="passive",
                outcome="triggered",
                reason="Triggered",
            )
        else:
            self.record_event(
                phrase=match.phrase,
                target=match.target,
                target_label=match.target_label,
                tier=match.tier,
                source="passive",
                outcome="blocked",
                reason=result.reason,
            )
