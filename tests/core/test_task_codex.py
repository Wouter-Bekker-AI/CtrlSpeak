"""Headless unit tests for strict read-only Codex CLI vision planner (`utils/task_codex.py`)."""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
import pytest

from utils import task_codex
from utils.route_health import ProviderError

pytestmark = pytest.mark.core_headless


def test_codex_child_env_strips_all_api_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-never-leak-to-codex")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-must-never-leak")
    monkeypatch.setenv("MY_CUSTOM_API_KEY", "secret-val")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://evil.invalid")
    env = task_codex._env()
    for key in env:
        assert not key.upper().endswith("_API_KEY")
    assert "OPENAI_API_KEY" not in env
    assert "OPENAI_BASE_URL" not in env


def test_codex_login_status_distinguishes_chatgpt_sub_from_signed_out_or_api_key():
    ok, detail = task_codex.login_status(
        "codex.exe",
        runner=lambda *a: (0, b"Logged in using ChatGPT\n", b""),
    )
    assert ok is True and "ChatGPT" in detail

    ok_api, detail_api = task_codex.login_status(
        "codex.exe",
        runner=lambda *a: (0, b"Logged in using API key\n", b""),
    )
    assert ok_api is False and "API key" in detail_api

    ok_out, _ = task_codex.login_status(
        "codex.exe",
        runner=lambda *a: (1, b"", b"Not logged in"),
    )
    assert ok_out is False


def test_codex_next_action_enforces_read_only_no_tools_flags_and_returns_usage():
    seen = {}

    def fake_runner(binary, args, cwd, valid, timeout, stdin_bytes):
        seen["binary"] = binary
        seen["args"] = list(args)
        seen["cwd"] = cwd
        seen["stdin"] = stdin_bytes.decode("utf-8")
        out_idx = args.index("-o") + 1
        out_path = Path(args[out_idx])
        assert "-i" in args
        img_path = Path(args[args.index("-i") + 1])
        assert img_path.is_file()
        assert Path(args[args.index("--output-schema") + 1]).is_file()
        payload = {
            "action": "click 420 310",
            "steps": ['type "hello"', "press enter"],
            "expect": "Submitted search",
            "review": False,
            "annotations": [],
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        events = "\n".join([
            json.dumps({"type": "thread.started", "thread_id": "t1"}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1200, "output_tokens": 85}}),
        ]).encode("utf-8")
        return 0, events, b""

    frame = Image.new("RGB", (320, 180), "white")
    answer, usage = task_codex.next_action(
        "C:/Apps/codex.exe",
        "gpt-6.2-sol",
        '{"goal":"search"}',
        frame,
        lambda: True,
        runner=fake_runner,
    )
    assert answer["action"] == "click 420 310"
    assert answer["steps"] == ['type "hello"', "press enter"]
    assert usage == {"input_tokens": 1200, "output_tokens": 85}
    args = seen["args"]
    assert args[0] == "exec"
    assert "-m" in args and args[args.index("-m") + 1] == "gpt-6.2-sol"
    assert "--sandbox" in args and args[args.index("--sandbox") + 1] == "read-only"
    assert "--web-search" in args and args[args.index("--web-search") + 1] == "disabled"
    assert "--no-read-memories" in args
    assert "--no-subagents" in args
    assert "--ephemeral" in args
    assert "--skip-git-repo-check" in args
    assert "--ignore-user-config" in args
    assert "--ignore-rules" in args
    disabled = [args[i + 1] for i, a in enumerate(args) if a == "--disable"]
    assert {"shell_tool", "apps", "multi_agent", "sleep_tool"} <= set(disabled)
    assert 'model_provider="openai"' in args
    # Temp frame directory is cleaned up automatically after the turn
    assert not Path(seen["cwd"]).exists()


@pytest.mark.parametrize("forbidden_item_type", ["command_execution", "mcp_tool_call", "file_change", "web_search"])
def test_codex_double_output_guard_rejects_any_tool_or_shell_event(forbidden_item_type):
    def rogue_runner(binary, args, cwd, valid, timeout, stdin_bytes):
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps({
            "action": 'reply "done"', "steps": [], "expect": "ok", "review": False, "annotations": [],
        }), encoding="utf-8")
        events = json.dumps({"type": "item.started", "item": {"type": forbidden_item_type}}).encode("utf-8")
        return 0, events, b""

    with pytest.raises(ProviderError) as exc_info:
        task_codex.next_action("codex.exe", "gpt-6.1-terra", '{"goal":"hi"}', None, lambda: True, runner=rogue_runner)
    assert exc_info.value.kind == "invalid_response"
    assert exc_info.value.failover_allowed is False


def test_codex_error_classification_for_quota_and_rate_limit():
    def quota_runner(*a):
        return 1, b"", b"Usage limit reached. Try again at 2026-12-30T23:00:00Z."

    with pytest.raises(ProviderError) as exc_q:
        task_codex.next_action("codex.exe", "gpt-6.1-terra", '{"goal":"hi"}', None, lambda: True, runner=quota_runner)
    assert exc_q.value.kind == "quota_exhausted"
    assert exc_q.value.reset_iso == "2026-12-30T23:00:00Z"

    def rate_runner(*a):
        return 1, b"", b"HTTP 429 rate limit exceeded, try again in 35s"

    with pytest.raises(ProviderError) as exc_r:
        task_codex.next_action("codex.exe", "gpt-6.1-terra", '{"goal":"hi"}', None, lambda: True, runner=rate_runner)
    assert exc_r.value.kind == "rate_limited"
    assert exc_r.value.retry_after_s == 35.0


def test_codex_passes_approval_policy_never_pace_effort_and_cached_minimal_fallback(monkeypatch):
    monkeypatch.setattr(task_codex, "_UNSUPPORTED_EFFORTS", {})
    seen_calls = []

    def ok_runner(binary, args, cwd, valid, timeout, stdin_bytes):
        seen_calls.append(list(args))
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps({
            "action": 'reply "ok"', "steps": [], "expect": "ok", "review": False, "annotations": [],
        }), encoding="utf-8")
        return 0, b"", b""

    frame = Image.new("RGB", (320, 180), "white")
    assert task_codex._jpeg_params_for_pace("quick") == (72, 2)
    assert task_codex._jpeg_params_for_pace("balanced") == (78, 2)
    for pace, expected_effort in (("quick", "none"), ("balanced", "low"), ("precise", "medium")):
        task_codex.next_action("codex.exe", "gpt-6.1-terra", '{"goal":"hi"}', frame, lambda: True, pace=pace, runner=ok_runner)
        args = seen_calls[-1]
        assert args[args.index("--effort") + 1] == expected_effort
        assert 'approval_policy="never"' in args
        assert args[args.index("--sandbox") + 1] == "read-only"

    # Process-level static schema file is reused across turns instead of rewritten every turn
    schema_paths = [call[call.index("--output-schema") + 1] for call in seen_calls]
    assert len(set(schema_paths)) == 1
    assert Path(schema_paths[0]).is_file()

    # When Codex rejects --effort none, retry once with low AND cache so subsequent quick turns skip none!
    fallback_efforts = []

    def reject_none_runner(binary, args, cwd, valid, timeout, stdin_bytes):
        eff = args[args.index("--effort") + 1]
        fallback_efforts.append(eff)
        if eff == "none":
            return 2, b"", b"error: invalid value 'none' for '--effort <EFFORT>': possible values: low, medium, high"
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps({
            "action": 'reply "fallback ok"', "steps": [], "expect": "ok", "review": False, "annotations": [],
        }), encoding="utf-8")
        return 0, b"", b""

    ans1, _ = task_codex.next_action(
        "codex.exe", "gpt-6.2-sol", '{"goal":"hi"}', None, lambda: True, pace="quick", runner=reject_none_runner
    )
    assert ans1["action"] == 'reply "fallback ok"'
    assert fallback_efforts == ["none", "low"]

    # Second quick call on the same model goes straight to "low" (no wasted retry!)
    ans2, _ = task_codex.next_action(
        "codex.exe", "gpt-6.2-sol", '{"goal":"hi"}', None, lambda: True, pace="quick", runner=reject_none_runner
    )
    assert ans2["action"] == 'reply "fallback ok"'
    assert fallback_efforts == ["none", "low", "low"]
