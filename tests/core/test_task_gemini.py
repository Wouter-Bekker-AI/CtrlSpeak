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


def test_antigravity_usage_dual_bucket_picks_tighter_gemini_limit_ignoring_other_families():
    # Live agy usage emits both Weekly and Five Hour Gemini buckets; 5-hour hitting 0% MUST win!
    dual_zero = (
        "Model Group\tLimit\tRemaining\tReset\n"
        "Claude Models\tFive Hour Limit Remaining\t5%\t2026-12-31T01:00:00Z\n"
        "Gemini 3 Pro (High/Low)\tWeekly Limit Remaining\t39%\t2026-12-31T11:05:34Z\n"
        "Gemini 3 Pro (High/Low)\tFive Hour Limit Remaining\t0%\t2026-12-31T03:20:54Z\n"
    )
    parsed = command_planner.parse_usage_output(dual_zero)
    assert parsed["ok"] is True
    assert parsed["remainingPct"] == 0
    assert parsed["resetIso"] == "2026-12-31T03:20:54Z"

    # Indented continuation line under Gemini still associates with Gemini, and tighter weekly wins when lower
    indented = (
        "Gemini 3 Pro\tWeekly Limit Remaining\t12%\t2026-12-31T11:05:34Z\n"
        "\tFive Hour Limit Remaining\t44%\t2026-12-31T03:20:54Z\n"
    )
    parsed2 = command_planner.parse_usage_output(indented)
    assert parsed2["ok"] is True
    assert parsed2["remainingPct"] == 12
    assert parsed2["resetIso"] == "2026-12-31T11:05:34Z"


def test_gemini_keep_alive_pool_pace_thinking_auto_drop_and_zero_token_test_connection(monkeypatch):
    monkeypatch.setattr(task_gemini, "_UNSUPPORTED_THINKING_MODELS", set())

    # 1. Schema exposes Skydive v0.16.1 circle/step/erase/stepNumber/spotlight/pin
    item_props = task_gemini.GEMINI_ANNOTATION_ITEM_SCHEMA["properties"]
    assert {"box", "arrow", "callout", "circle", "step", "erase", "clear"} <= set(item_props["kind"]["enum"])
    assert {"stepNumber", "spotlight", "pin"} <= set(item_props)

    # 2. Pace-aware thinkingConfig + HTTP 400 cached auto-drop
    payloads = []

    def thinking_poster(key, model, body, *, route_id="gemini_free"):
        parsed = json.loads(body.decode("utf-8"))
        payloads.append(parsed)
        if "thinkingConfig" in parsed["generationConfig"] and model == "gemini-3.8-flash":
            raise task_gemini._RejectedGeminiOptionError(
                400, "Unknown name 'thinkingConfig' at generation_config", b"{}", {}
            )
        return {
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 10, "totalTokenCount": 60},
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps({
                "action": 'reply "ok"', "steps": [], "expect": "ok", "review": False, "annotations": []
            })}]}}],
        }

    frame = Image.new("RGB", (200, 120), "white")
    task_gemini.next_action("AIza-k", "gemini-3.5-flash", "{}", frame, lambda: True, pace="quick", poster=thinking_poster)
    assert payloads[-1]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    task_gemini.next_action("AIza-k", "gemini-3.5-flash", "{}", frame, lambda: True, pace="balanced", poster=thinking_poster)
    assert payloads[-1]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 512}
    task_gemini.next_action("AIza-k", "gemini-3.5-flash", "{}", frame, lambda: True, pace="precise", poster=thinking_poster)
    assert "thinkingConfig" not in payloads[-1]["generationConfig"]

    # Auto-drop on HTTP 400 + cached on subsequent turn
    payloads.clear()
    task_gemini.next_action("AIza-k", "gemini-3.8-flash", "{}", None, lambda: True, pace="quick", poster=thinking_poster)
    assert len(payloads) == 2
    assert "thinkingConfig" in payloads[0]["generationConfig"]
    assert "thinkingConfig" not in payloads[1]["generationConfig"]
    payloads.clear()
    task_gemini.next_action("AIza-k", "gemini-3.8-flash", "{}", None, lambda: True, pace="quick", poster=thinking_poster)
    assert len(payloads) == 1 and "thinkingConfig" not in payloads[0]["generationConfig"]

    # 3. _GeminiKeepAlivePool reuses one HTTPSConnection across sequential calls
    created = []

    class FakeReply:
        def __init__(self, status=200, data=b'{"name":"models/gemini-3.5-flash"}', will_close=False):
            self.status = status
            self._data = data
            self.will_close = will_close

        def getheaders(self):
            return [("Content-Type", "application/json")]

        def read(self, _n):
            return self._data

    class FakeConn:
        def __init__(self, host, timeout=35.0, context=None):
            self.host = host
            self.timeout = timeout
            self.requests = []
            self.closed = False
            created.append(self)

        def request(self, method, path, body=None, headers=None):
            self.requests.append((method, path, dict(headers or {})))

        def getresponse(self):
            return FakeReply()

        def close(self):
            self.closed = True

    monkeypatch.setattr(task_gemini.http.client, "HTTPSConnection", FakeConn)
    pool = task_gemini._GeminiKeepAlivePool()
    st1, _, _ = pool.get("AIza-secret", "/v1beta/models/gemini-3.5-flash")
    st2, _, _ = pool.get("AIza-secret", "/v1beta/models/gemini-3.5-flash")
    assert st1 == 200 and st2 == 200
    assert len(created) == 1 and len(created[0].requests) == 2
    assert created[0].requests[0][2]["x-goog-api-key"] == "AIza-secret"
    assert "AIza-secret" not in created[0].requests[0][1]
    pool.close()

    # 4. Zero-token test_connection() verifies supportedGenerationMethods includes generateContent
    ok_meta = json.dumps({"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]}).encode()
    ok, label, ms = task_gemini.test_connection(
        "AIza-valid",
        "gemini-3.5-flash",
        route_id="gemini_free",
        getter=lambda key, path, timeout=10.0: (200, ok_meta, {}) if path == "/v1beta/models/gemini-3.5-flash" else (404, b"{}", {}),
    )
    assert ok is True and label.startswith("Model listed · ") and ms >= 1

    # HTTP 200 metadata without generateContent or marked deprecated is rejected cleanly (no false Verified!)
    no_gen_meta = json.dumps({"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["embedContent"]}).encode()
    with pytest.raises(ProviderError, match="generateContent"):
        task_gemini.test_connection(
            "AIza-valid", "gemini-3.5-flash", route_id="gemini_free",
            getter=lambda *a, **kw: (200, no_gen_meta, {}),
        )
    dep_meta = json.dumps({"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"], "deprecated": True}).encode()
    with pytest.raises(ProviderError, match="deprecated"):
        task_gemini.test_connection(
            "AIza-valid", "gemini-3.5-flash", route_id="gemini_free",
            getter=lambda *a, **kw: (200, dep_meta, {}),
        )

    with pytest.raises(ProviderError) as exc_401:
        task_gemini.test_connection(
            "AIza-bad", "gemini-3.5-flash", route_id="gemini_free",
            getter=lambda *a, **kw: (401, b'{"error":{"message":"API key not valid."}}', {}),
        )
    assert exc_401.value.kind == "auth_failed"


def test_v0163_gemini_single_bounded_5xx_retry_respects_cancel_and_never_retries_429(monkeypatch):
    from utils.command_intents import Unavailable
    from utils.route_health import classify_gemini_error

    slept = []
    monkeypatch.setattr(task_gemini, "_TRANSIENT_RETRY_DELAY_S", 0.01)
    monkeypatch.setattr(task_gemini.time, "sleep", lambda s: slept.append(s))

    ok_payload = {
        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12, "totalTokenCount": 52},
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps({
            "action": 'reply "Recovered"', "steps": [], "expect": "ok", "review": False, "annotations": []
        })}]}}],
    }

    # 1. Transient HTTP 503 recovers cleanly on single retry
    attempts_503 = []

    def flaky_503(key, model, body, *, route_id="gemini_free"):
        attempts_503.append(1)
        if len(attempts_503) == 1:
            raise classify_gemini_error(503, b'{"error":{"message":"high demand"}}', {}, route_id=route_id)
        return ok_payload

    parsed, usage = task_gemini.next_action(
        "AIza-k", "gemini-3.5-flash", "{}", None, lambda: True, poster=flaky_503
    )
    assert parsed["action"] == 'reply "Recovered"'
    assert len(attempts_503) == 2 and usage["input_tokens"] == 40

    # 2. Persistent HTTP 503 fails after exactly 2 attempts (never loops!)
    attempts_persist = []

    def always_503(key, model, body, *, route_id="gemini_free"):
        attempts_persist.append(1)
        raise classify_gemini_error(503, b'{"error":{"message":"overloaded"}}', {}, route_id=route_id)

    with pytest.raises(ProviderError) as exc_503:
        task_gemini.next_action("AIza-k", "gemini-3.5-flash", "{}", None, lambda: True, poster=always_503)
    assert len(attempts_persist) == 2 and exc_503.value.http_status == 503

    # 3. HTTP 429 NEVER retries locally (fails immediately on attempt 1 so failover kicks in!)
    attempts_429 = []

    def always_429(key, model, body, *, route_id="gemini_free"):
        attempts_429.append(1)
        raise classify_gemini_error(429, b'{"error":{"status":"RESOURCE_EXHAUSTED"}}', {}, route_id=route_id)

    with pytest.raises(ProviderError) as exc_429:
        task_gemini.next_action("AIza-k", "gemini-3.5-flash", "{}", None, lambda: True, poster=always_429)
    assert len(attempts_429) == 1 and exc_429.value.kind == "rate_limited"

    # 4. Cancellation during retry sleep aborts immediately without sending 2nd request
    state = {"valid": True, "calls": 0}

    def cancel_on_502(key, model, body, *, route_id="gemini_free"):
        state["calls"] += 1
        state["valid"] = False
        raise classify_gemini_error(502, b"bad gateway", {}, route_id=route_id)

    with pytest.raises(Unavailable, match="interrupted"):
        task_gemini.next_action(
            "AIza-k", "gemini-3.5-flash", "{}", None, lambda: state["valid"], poster=cancel_on_502
        )
    assert state["calls"] == 1


@pytest.mark.parametrize("metadata", [b"", b"{bad", b"[]", b'{"name":"models/gemini-3.5-flash"}',
                                      b'{"name":"models/other","supportedGenerationMethods":["generateContent"]}'])
def test_model_check_rejects_incomplete_or_wrong_metadata(metadata):
    with pytest.raises(ProviderError):
        task_gemini.test_connection("test", "gemini-3.5-flash", getter=lambda *a, **kw: (200, metadata, {}))


@pytest.mark.parametrize("paid", [False, True])
def test_live_generation_probe_checks_a_real_response_with_no_user_content(monkeypatch, tmp_path, paid):
    from utils import route_health, agent_routing
    rid = "gemini_paid" if paid else "gemini_free"
    ledger = route_health.SpendLedger(tmp_path / "spend.sqlite3")
    cfg = agent_routing.default_route_config(rid)
    key = "secret-never-in-body"
    requests = []
    allowed = False
    monkeypatch.setattr(credential_store, "gemini_free_confirmed", lambda k: allowed and k == key)
    def run():
        return task_gemini.test_generation(key, cfg["model"], route_id=rid, ledger=ledger,
                                           config=cfg, valid=lambda: True)
    reply = {"usageMetadata": {"promptTokenCount": 6, "totalTokenCount": 15, "candidatesTokenCount": 1},
             "candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}]}
    def post(auth, path, body, **kwargs):
        assert auth == key and path.endswith(cfg["model"] + ":generateContent")
        assert json.loads(body) == {"contents": [{"role": "user", "parts": [{"text": "Reply with exactly OK."}]}],
                                    "generationConfig": {"maxOutputTokens": 64}}
        requests.append(path)
        return 200, json.dumps(reply).encode(), {}
    monkeypatch.setattr(task_gemini._POOL, "post", post)
    with pytest.raises(ProviderError):
        run()
    assert not requests
    if paid:
        cfg.update(paid_opt_in=True, spending_limit_usd=0)
        with pytest.raises(ProviderError, match="limit"):
            run()
        assert not requests
        cfg.update(spending_limit_usd=1)
    allowed = True
    ok, label, ms = run()
    assert ok and "Generated OK" in label and "tier" not in label.lower() and ms >= 1
    state = ledger.snapshot(rid, cfg)
    assert state["calls"] == 1 and state["inputTokens"] == 6 and state["outputTokens"] == 9
    assert (state["billedSpendUsd"] > 0) == paid
    for wrong in ("refusal", "", "content-never-to-be-shown"):
        reply["candidates"][0]["content"]["parts"][0]["text"] = wrong
        with pytest.raises(ProviderError, match="No complete OK") as error:
            run()
        assert "content-never" not in str(error.value) and key not in str(error.value)
    assert len(requests) == 4 and ledger.snapshot(rid, cfg)["calls"] == 4
