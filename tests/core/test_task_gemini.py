"""Headless unit tests for direct Gemini Free/Paid planner & Antigravity CLI model/usage support."""
from __future__ import annotations

import json
from PIL import Image
import pytest

from utils import command_planner, credential_store, task_gemini
from utils.route_health import ProviderError

pytestmark = pytest.mark.core_headless


def test_gemini_free_and_paid_keys_are_strictly_isolated(monkeypatch):
    stored = {
        "gemini_free": "AIza-free-project-key",
        "gemini_paid": "AIza-paid-project-key",
    }
    monkeypatch.setattr(credential_store, "load_agent_api_key", lambda rid: stored.get(rid))
    assert task_gemini.resolve_gemini_key("gemini_free") == "AIza-free-project-key"
    assert task_gemini.resolve_gemini_key("gemini_paid") == "AIza-paid-project-key"
    assert task_gemini.resolve_gemini_key("openai_paid") == ""

    # Removing free key NEVER falls back to paid key
    stored.pop("gemini_free")
    assert task_gemini.resolve_gemini_key("gemini_free") == ""
    assert task_gemini.resolve_gemini_key("gemini_paid") == "AIza-paid-project-key"


def test_gemini_next_action_sends_selected_model_schema_and_returns_usage():
    seen = []

    def poster(key, model, body, *, route_id="gemini_free"):
        seen.append((key, model, route_id, json.loads(body.decode("utf-8"))))
        return {
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 140, "totalTokenCount": 1040},
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps({
                                    "action": "click 500 500",
                                    "steps": ['type "Cape Town"'],
                                    "expect": "Typed text",
                                    "review": False,
                                    "annotations": [],
                                })
                            }
                        ]
                    },
                }
            ],
        }

    frame = Image.new("RGB", (240, 140), "white")
    answer, usage = task_gemini.next_action(
        "AIza-paid-key",
        "gemini-helium",
        '{"goal":"type"}',
        frame,
        lambda: True,
        route_id="gemini_paid",
        poster=poster,
    )
    assert answer["action"] == "click 500 500"
    assert usage == {"input_tokens": 900, "output_tokens": 140}
    key, model, rid, payload = seen[0]
    assert key == "AIza-paid-key" and model == "gemini-helium" and rid == "gemini_paid"
    schema = payload["generationConfig"]["responseSchema"]
    # Gemini OpenAPI 3.0 responseSchema omits unsupported additionalProperties and uses nullable: True
    assert "additionalProperties" not in schema
    assert schema["properties"]["annotations"]["items"]["properties"]["x"]["nullable"] is True
    assert len(payload["contents"][0]["parts"]) == 2
    assert payload["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"


def test_gemini_safety_refusal_does_not_failover():
    def safety_poster(*a, **kw):
        return {"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}

    with pytest.raises(ProviderError) as exc_info:
        task_gemini.next_action("AIza-free", "gemini-3.5-flash-lite", "{}", None, lambda: True, poster=safety_poster)
    assert exc_info.value.kind == "invalid_response"
    assert exc_info.value.failover_allowed is False


def test_antigravity_structured_accepts_selected_model_and_parses_usage_output():
    usage = command_planner.parse_usage_output(
        "Model Group\tLimit\tRemaining\tReset\n"
        "Gemini Models\tFive Hour Limit Remaining\t71%\t2026-12-30T22:20:54Z\n"
    )
    assert usage["ok"] is True
    assert usage["remainingPct"] == 71
    assert usage["resetIso"] == "2026-12-30T22:20:54Z"

    # Parameterized _structured validates non-default selected Antigravity models cleanly
    lines = "\n".join([
        json.dumps({"event": "init", "init": {
            "agent": "ctrlspeak-desktop",
            "model": "gemini-4-neon-medium",
            "tools": [],
            "permission_mode": "default",
        }}),
        json.dumps({"event": "result", "result": {
            "status": "SUCCESS",
            "structured_output": {"action": 'reply "ok"', "expect": "ok", "review": False},
        }}),
    ]).encode("utf-8")
    parsed = command_planner._structured(lines, "ctrlspeak-desktop", expected_model="gemini-4-neon-medium")
    assert parsed["action"] == 'reply "ok"'

    # Unexpected model is still rejected fail-closed
    with pytest.raises(Exception):
        command_planner._structured(lines, "ctrlspeak-desktop", expected_model="gemini-helium-high")

    # agy.exe 1.6.1 catalog tools in init + JSON in result.response succeeds when ZERO tools ran,
    # while ANY executed tool step_update is STILL strictly rejected fail-closed!
    agy161_ok = "\n".join([
        json.dumps({"event": "init", "init": {
            "agent": "ctrlspeak-desktop",
            "model": "gemini-helium-medium",
            "tools": ["ask_custom_permission", "run_command"],
            "permission_mode": "request-review",
        }}),
        json.dumps({"event": "step_update", "step_update": {"step_type": "user_input"}}),
        json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response"}}),
        json.dumps({"event": "result", "result": {
            "status": "SUCCESS",
            "response": '{"action": "reply \\"Notepad is open\\"", "expect": "Answer shown", "review": false}\n',
        }}),
    ]).encode("utf-8")
    out161 = command_planner._structured(
        agy161_ok, "ctrlspeak-desktop", expected_model="gemini-helium-medium", allow_catalog_tools=True
    )
    assert out161["action"] == 'reply "Notepad is open"'

    agy161_tool_call = "\n".join([
        json.dumps({"event": "init", "init": {
            "agent": "ctrlspeak-desktop",
            "model": "gemini-helium-medium",
            "tools": ["run_command"],
            "permission_mode": "request-review",
        }}),
        json.dumps({"event": "step_update", "step_update": {"step_type": "tool", "tool_info": {"name": "run_command"}}}),
        json.dumps({"event": "result", "result": {
            "status": "SUCCESS",
            "response": '{"action": "reply \\"ok\\"", "expect": "ok", "review": false}',
        }}),
    ]).encode("utf-8")
    with pytest.raises(Exception):
        command_planner._structured(
            agy161_tool_call, "ctrlspeak-desktop", expected_model="gemini-helium-medium", allow_catalog_tools=True
        )
