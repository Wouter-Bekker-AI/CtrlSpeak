"""Headless unit tests for persistent rotating Desktop Agent JSONL log (`utils/agent_log.py`)."""
from __future__ import annotations

import json
import pytest

from utils import agent_log

pytestmark = pytest.mark.core_headless


def test_agent_log_records_structured_turns_and_scrubs_secrets(tmp_path):
    log_file = tmp_path / "agent-runs.jsonl"
    builder = agent_log.RunLogBuilder(
        prompt="Open https://user:secretpass@example.com with sk-proj-supersecretkey123456",
        input_mode="voice",
        approval_mode="none",
        route_id="openai_sub",
        model="gpt-6.1-terra",
        queued_count=1,
    )
    builder.record_turn(
        turn_index=1,
        route_id="openai_sub",
        model="gpt-6.1-terra",
        observe_ms=42,
        plan_ms=1850,
        action_ms=120,
        review_ms=0,
        actions=[{"verb": "open", "raw": 'open "https://www.wikipedia.org"'}],
        expect="Open Wikipedia",
        review_triggered=False,
        review_reason="",
        changed=True,
        outcome="Bearer mySuperSecretToken987654 and AIzaSyDummySecretKey1234567890",
        error="",
    )
    assert builder.flush(
        final_result="done",
        final_evidence="Wikipedia The Free Encyclopedia",
        pause_reason="",
        total_ms=2100,
        failovers=0,
        queued_count=1,
        log_path=log_file,
    ) is True
    # Second flush is a clean no-op (never duplicates records)
    assert builder.flush(final_result="done", log_path=log_file) is False

    raw = log_file.read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    assert len(lines) == 1
    assert "sk-proj-supersecretkey123456" not in raw
    assert "AIzaSyDummySecretKey1234567890" not in raw
    assert "mySuperSecretToken987654" not in raw
    assert "secretpass" not in raw

    entry = json.loads(lines[0])
    assert entry["run_id"] and entry["timestamp_utc"] and entry["app_version"]
    assert entry["input_mode"] == "voice"
    assert entry["approval_mode"] == "none"
    assert entry["route_id"] == "openai_sub"
    assert entry["model"] == "gpt-6.1-terra"
    assert entry["final_result"] == "done"
    assert entry["final_evidence"] == "Wikipedia The Free Encyclopedia"
    assert entry["total_ms"] == 2100 and entry["failovers"] == 0 and entry["queued_count"] == 1
    assert len(entry["turns"]) == 1
    assert entry["turns"][0]["turn_index"] == 1
    assert entry["turns"][0]["observe_ms"] == 42 and entry["turns"][0]["plan_ms"] == 1850


def test_agent_log_rotates_cleanly_at_threshold_and_never_raises(tmp_path):
    log_file = tmp_path / "agent-runs.jsonl"
    backup_file = tmp_path / "agent-runs.1.jsonl"
    payload = {"run_id": "r1", "prompt": "x" * 600, "turns": []}
    assert agent_log.append_run(payload, log_path=log_file, max_bytes=1024) is True
    assert agent_log.append_run({**payload, "run_id": "r2"}, log_path=log_file, max_bytes=1024) is True
    assert log_file.stat().st_size >= 1024
    # Next append rotates agent-runs.jsonl -> agent-runs.1.jsonl
    assert agent_log.append_run({**payload, "run_id": "r3"}, log_path=log_file, max_bytes=1024) is True
    assert backup_file.is_file()
    assert json.loads(log_file.read_text(encoding="utf-8").strip())["run_id"] == "r3"

    # Unwritable path (directory) returns False cleanly and never raises
    bad_dir = tmp_path / "as_dir"
    bad_dir.mkdir()
    assert agent_log.append_run(payload, log_path=bad_dir) is False
