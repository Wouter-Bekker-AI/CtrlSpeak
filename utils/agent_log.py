"""Persistent, rotating, privacy-scrubbed local JSONL log for Desktop Agent runs.

Writes one structured JSON object per completed/paused/failed run to
``%APPDATA%\\CtrlSpeak\\agent-runs.jsonl`` (auto-rotating to ``agent-runs.1.jsonl``
at 5 MB). Never throws or blocks task execution, and scrubs credentials/tokens
before hitting disk.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
from typing import Any
import uuid

from utils.config_paths import get_config_dir
from utils.screen_privacy import scrub
from utils.version import APP_VERSION

LOG_FILENAME = "agent-runs.jsonl"
MAX_LOG_BYTES = 5 * 1024 * 1024  # 5 MB rotation threshold

_WRITE_LOCK = threading.Lock()
_EXTRA_SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}\b", re.I),
    re.compile(r"\b(password|passcode|api[_-]?key|secret|token)\s*[:=]\s*[^\s,;\"']+", re.I),
)


def default_log_path() -> Path:
    """Return the default rotating JSONL path inside CtrlSpeak's config directory."""
    return get_config_dir() / LOG_FILENAME


def _scrub_string(value: str, *, max_len: int = 800) -> str:
    text = scrub(str(value or ""))
    for pattern in _EXTRA_SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    if len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return text


def scrub_record(obj: Any, *, _depth: int = 0) -> Any:
    """Recursively scrub strings inside a structured run record before writing to disk."""
    if _depth > 8:
        return "[truncated]"
    if isinstance(obj, str):
        return _scrub_string(obj)
    if isinstance(obj, dict):
        return {str(k): scrub_record(v, _depth=_depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_record(v, _depth=_depth + 1) for v in obj]
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return _scrub_string(str(obj))


def _rotated_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.1{path.suffix}")


def append_run(
    record: dict[str, Any],
    *,
    log_path: Path | str | None = None,
    max_bytes: int = MAX_LOG_BYTES,
) -> bool:
    """Scrub and append one JSONL run record, rotating at ``max_bytes``. Never raises."""
    try:
        target = Path(log_path) if log_path is not None else default_log_path()
        clean = scrub_record(record)
        line = json.dumps(clean, ensure_ascii=False, separators=(",", ":")) + "\n"
        with _WRITE_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                try:
                    if target.stat().st_size >= max(1024, int(max_bytes)):
                        backup = _rotated_path(target)
                        os.replace(target, backup)
                except OSError:
                    pass
            with target.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
                fh.flush()
        return True
    except Exception:
        return False


class RunLogBuilder:
    """In-memory structured collector for one Desktop Agent run."""

    def __init__(
        self,
        *,
        prompt: str,
        input_mode: str = "text",
        approval_mode: str = "dangerous",
        route_id: str = "",
        model: str = "",
        queued_count: int = 0,
    ) -> None:
        self.run_id = uuid.uuid4().hex[:12]
        self.timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.app_version = APP_VERSION
        self.input_mode = "voice" if input_mode == "voice" else "text"
        self.prompt = _scrub_string(prompt, max_len=600)
        self.approval_mode = str(approval_mode or "dangerous")
        self.route_id = str(route_id or "")
        self.model = str(model or "")
        self.queued_count = max(0, int(queued_count or 0))
        self.turns: list[dict[str, Any]] = []
        self._flushed = False

    def record_turn(
        self,
        *,
        turn_index: int,
        route_id: str,
        model: str,
        observe_ms: int = 0,
        plan_ms: int = 0,
        action_ms: int = 0,
        review_ms: int = 0,
        actions: list[dict[str, Any]] | None = None,
        expect: str = "",
        review_triggered: bool = False,
        review_reason: str = "",
        changed: bool = False,
        outcome: str = "",
        error: str = "",
    ) -> None:
        self.route_id = str(route_id or self.route_id)
        self.model = str(model or self.model)
        entry = {
            "turn_index": int(turn_index),
            "route_id": str(route_id or ""),
            "model": str(model or ""),
            "observe_ms": max(0, int(observe_ms)),
            "plan_ms": max(0, int(plan_ms)),
            "action_ms": max(0, int(action_ms)),
            "review_ms": max(0, int(review_ms)),
            "actions": [scrub_record(a) for a in (actions or ())],
            "expect": _scrub_string(expect, max_len=240),
            "review_triggered": bool(review_triggered),
            "review_reason": _scrub_string(review_reason, max_len=160),
            "changed": bool(changed),
            "outcome": _scrub_string(outcome, max_len=300),
            "error": _scrub_string(error, max_len=300),
        }
        self.turns.append(entry)

    def build(
        self,
        *,
        final_result: str,
        final_evidence: str = "",
        pause_reason: str = "",
        total_ms: int = 0,
        failovers: int = 0,
        queued_count: int | None = None,
    ) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "run_id": self.run_id,
            "app_version": self.app_version,
            "input_mode": self.input_mode,
            "prompt": self.prompt,
            "approval_mode": self.approval_mode,
            "route_id": self.route_id,
            "model": self.model,
            "turns": list(self.turns),
            "final_result": _scrub_string(final_result, max_len=120),
            "final_evidence": _scrub_string(final_evidence, max_len=320),
            "pause_reason": _scrub_string(pause_reason, max_len=240),
            "total_ms": max(0, int(total_ms)),
            "failovers": max(0, int(failovers)),
            "queued_count": self.queued_count if queued_count is None else max(0, int(queued_count)),
        }

    def flush(
        self,
        *,
        final_result: str,
        final_evidence: str = "",
        pause_reason: str = "",
        total_ms: int = 0,
        failovers: int = 0,
        queued_count: int | None = None,
        log_path: Path | str | None = None,
    ) -> bool:
        if self._flushed:
            return False
        self._flushed = True
        rec = self.build(
            final_result=final_result,
            final_evidence=final_evidence,
            pause_reason=pause_reason,
            total_ms=total_ms,
            failovers=failovers,
            queued_count=queued_count,
        )
        return append_run(rec, log_path=log_path)
