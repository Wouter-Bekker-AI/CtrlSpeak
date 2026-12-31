"""Small, content-free timings for the most recent desktop task.

No screen data, prompts, controls, application names or arbitrary error strings
are accepted as telemetry. Nothing here reads or writes a file or the network.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import threading
import time

from utils import agent_routing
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
_KNOWN_MODELS = frozenset(
    mid for rid in agent_routing.ROUTE_IDS for mid in agent_routing.supported_model_ids(rid)
) | frozenset(agent_routing.MODEL_PRICING_USD_PER_M)


def _valid_model(model: object) -> str:
    value = str(model or "").strip()
    return value if value in _KNOWN_MODELS else ""


def _cost_tier(provider: str) -> str:
    if provider in ("openai_paid", "gemini_paid"):
        return "paid"
    if provider in ("gemini_free", "gemini"):
        return "free"
    return "sub"


def _ms(seconds):
    return max(0, min(3_600_000, round(seconds * 1000)))


class RunTrace:
    """One runner, with an independent lock so cancellation can freeze an unfinished wait."""

    def __init__(
        self,
        provider,
        mode,
        *,
        spoken=False,
        model="",
        vision_preferred=False,
        clock=time.monotonic,
    ):
        self._clock = clock
        self._lock = threading.Lock()
        self._provider = provider if provider in _PROVIDERS else "unknown"
        self._mode = mode if mode in _MODES else "run"
        self._source = "voice" if spoken else "text"
        self._model = _valid_model(model)
        self._vision_preferred = bool(vision_preferred)
        self._estimated_cost_usd = 0.0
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

    def set_route(self, provider, model=""):
        with self._lock:
            if provider in _PROVIDERS:
                self._provider = provider
            clean_model = _valid_model(model)
            if clean_model:
                self._model = clean_model

    def set_vision_preferred(self, preferred: bool) -> None:
        with self._lock:
            self._vision_preferred = bool(preferred)

    def add_cost(self, usd: float) -> None:
        if isinstance(usd, bool):
            return
        try:
            val = float(usd)
        except (TypeError, ValueError):
            return
        if not math.isfinite(val) or val <= 0.0:
            return
        with self._lock:
            self._estimated_cost_usd = round(min(1000.0, self._estimated_cost_usd + val), 6)

    def failover(self, new_provider, reason_kind="", *, new_model=""):
        with self._lock:
            self._failovers += 1
            if new_provider in _PROVIDERS:
                self._provider = new_provider
            clean_model = _valid_model(new_model)
            if clean_model:
                self._model = clean_model
            if reason_kind in _FAILOVER_REASONS:
                self._fallback_reason = reason_kind

    def snapshot(self, *, result, total_ms, recoveries=0, refreshes=0):
        ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            elapsed = dict(self._elapsed)
            now = self._clock()
            for phase, started in self._pending.items():
                elapsed[phase] += max(0., now - started)
            return {
                "version": APP_VERSION,
                "timestampUtc": ts_utc,
                "mode": self._mode,
                "engine": self._provider,
                "model": self._model,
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
                "estimatedCostUsd": round(self._estimated_cost_usd, 6),
                "costTier": _cost_tier(self._provider),
                "visionPreferred": self._vision_preferred,
                "replans": max(0, int(recoveries)),
                "movedTargets": max(0, int(refreshes)),
            }

    def recent_entry(self, *, result, total_ms, recoveries=0, refreshes=0) -> dict:
        """Compact content-free entry for the 15-run Recent Runs activity table."""
        snap = self.snapshot(result=result, total_ms=total_ms, recoveries=recoveries, refreshes=refreshes)
        rid = snap["engine"]
        route_label = (
            agent_routing.route_label(rid, short=True)
            if rid in agent_routing.ROUTE_META
            else rid.capitalize()
        )
        return {
            "timestampUtc": snap["timestampUtc"],
            "mode": "task" if snap["mode"] == "run" else snap["mode"],
            "routeId": rid,
            "routeLabel": route_label,
            "model": snap["model"],
            "turns": snap["turns"],
            "wallMs": snap["totalMs"],
            "failovers": snap["failovers"],
            "fallbackReason": snap["fallbackReason"],
            "estimatedCostUsd": snap["estimatedCostUsd"],
            "costTier": snap["costTier"],
            "outcome": snap["result"],
            "visionPreferred": snap["visionPreferred"],
        }

    def report(self, **fields):
        return json.dumps(self.snapshot(**fields), ensure_ascii=False, indent=2)
