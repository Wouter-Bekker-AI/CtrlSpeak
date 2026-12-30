"""Small, content-free timings for the most recent desktop task.

No screen data, prompts, controls, application names or arbitrary error strings
are accepted as telemetry. Nothing here reads or writes a file or the network.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import threading
import time

from utils.version import APP_VERSION

_PHASES = ("observe", "plan", "review")
_VERBS = {
    "el_press": "click", "el_type": "type", "el_focus": "focus", "type": "type",
    "open": "open", "click": "click", "double": "double-click", "move": "hover",
    "drag": "drag", "window": "window", "press": "key", "scroll": "scroll",
    "inspect": "inspect", "wait": "wait", "note": "note", "point": "point",
}
_PROVIDERS = (
    "openai", "helium", "gemini",
    "openai_sub", "antigravity_sub", "gemini_free", "gemini_paid", "openai_paid",
)
_MODES = ("run", "ask", "guide")
_RESULTS = ("done", "reply", "question", "paused", "cancelled", "guide", "stopped", "unverified")
_EVIDENCE = ("none", "screen", "visual", "marks")
_FAILOVER_REASONS = frozenset({
    "rate_limited", "credit_exhausted", "quota_exhausted",
    "budget_reached", "auth_failed", "unavailable",
})


def _ms(seconds):
    return max(0, min(3_600_000, round(seconds * 1000)))


class RunTrace:
    """One runner, with an independent lock so cancellation can freeze an unfinished wait."""

    def __init__(self, provider, mode, *, spoken=False, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._provider = provider if provider in _PROVIDERS else "unknown"
        self._mode = mode if mode in _MODES else "run"
        self._source = "voice" if spoken else "text"
        self._elapsed = dict.fromkeys(_PHASES, 0.)
        self._counts = dict.fromkeys(_PHASES, 0)
        self._pending = {}
        self._actions = []
        self._batches = 0
        self._interrupted = 0
        self._failovers = 0
        self._fallback_reason = ""
        self._evidence = "none"

    @contextmanager
    def track(self, phase):
        if phase not in _PHASES:
            raise ValueError("Unknown timing phase")
        with self._lock:
            self._counts[phase] += 1
            self._pending[phase] = self._clock()
        try:
            yield
        finally:
            with self._lock:
                self._elapsed[phase] += max(0., self._clock() - self._pending.pop(phase))

    def action(self, verb):
        if verb in _VERBS:
            with self._lock:
                if len(self._actions) < 180:
                    self._actions.append(_VERBS[verb])

    def batch(self, *, interrupted):
        with self._lock:
            self._batches += 1
            self._interrupted += int(bool(interrupted))

    def evidence(self, category):
        if category in _EVIDENCE:
            with self._lock:
                self._evidence = category

    def failover(self, new_provider, reason_kind=""):
        with self._lock:
            self._failovers += 1
            if new_provider in _PROVIDERS:
                self._provider = new_provider
            if reason_kind in _FAILOVER_REASONS:
                self._fallback_reason = reason_kind

    def snapshot(self, *, result, total_ms, recoveries=0, refreshes=0):
        with self._lock:
            elapsed = dict(self._elapsed)
            now = self._clock()
            for phase, started in self._pending.items():
                elapsed[phase] += max(0., now - started)
            return {
                "version": APP_VERSION,
                "mode": self._mode,
                "engine": self._provider,
                "input": self._source,
                "result": result if result in _RESULTS else "stopped",
                "evidence": self._evidence,
                "totalMs": max(0, min(3_600_000, int(total_ms))),
                "observeMs": _ms(elapsed["observe"]),
                "planMs": _ms(elapsed["plan"]),
                "reviewMs": _ms(elapsed["review"]),
                "observations": self._counts["observe"],
                "turns": self._counts["plan"],
                "reviews": self._counts["review"],
                "actions": list(self._actions),
                "batches": self._batches,
                "interruptedBatches": self._interrupted,
                "failovers": self._failovers,
                "fallbackReason": self._fallback_reason,
                "replans": max(0, int(recoveries)),
                "movedTargets": max(0, int(refreshes)),
            }

    def report(self, **fields):
        return json.dumps(self.snapshot(**fields), ensure_ascii=False, indent=2)
