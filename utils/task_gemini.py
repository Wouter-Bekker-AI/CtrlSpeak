"""Direct HTTPS Gemini API vision planner for independent Free and Paid API routes.

Uses ``generativelanguage.googleapis.com/v1beta/models/<model>:generateContent``
with ``x-goog-api-key`` header (never in URL query string), strict JSON schema
supporting ``annotations`` and ``steps``, usage metadata for spend metering, and
accurate classification of transient 429 rate limits vs billing exhaustion.
"""
from __future__ import annotations

import base64
import http.client
import json
import ssl
from typing import Any

from utils import credential_store, task_openai
from utils.agent_routing import default_model_for, supported_model_ids
from utils.command_intents import Unavailable
from utils.route_health import ProviderError, classify_gemini_error

GEMINI_HOST = "generativelanguage.googleapis.com"
_SSL_CONTEXT = ssl.create_default_context()

# Gemini generateContent responseSchema uses OpenAPI 3.0 subset (`nullable: True`).
GEMINI_ANNOTATION_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["kind"],
    "properties": {
        "kind": {"type": "string", "enum": ["box", "arrow", "callout", "clear"]},
        "id": {"type": "string", "nullable": True},
        "element": {"type": "integer", "nullable": True},
        "x": {"type": "number", "nullable": True},
        "y": {"type": "number", "nullable": True},
        "w": {"type": "number", "nullable": True},
        "h": {"type": "number", "nullable": True},
        "x2": {"type": "number", "nullable": True},
        "y2": {"type": "number", "nullable": True},
        "text": {"type": "string", "nullable": True},
        "placement": {
            "type": "string",
            "enum": ["auto", "above", "below", "left", "right"],
            "nullable": True,
        },
        "color": {
            "type": "string",
            "enum": ["aurora", "blue", "cyan", "green", "amber", "red", "purple"],
            "nullable": True,
        },
        "arrow": {"type": "boolean", "nullable": True},
        "curved": {"type": "boolean", "nullable": True},
    },
}

GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["action", "steps", "expect", "review", "annotations"],
    "properties": {
        "action": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}},
        "expect": {"type": "string"},
        "review": {"type": "boolean"},
        "annotations": {"type": "array", "items": GEMINI_ANNOTATION_ITEM_SCHEMA},
    },
}


def resolve_gemini_key(route_id: str, commands=None) -> str:
    """Resolve dedicated key strictly for ``gemini_free`` or ``gemini_paid`` (never cross-shared)."""
    if route_id not in ("gemini_free", "gemini_paid"):
        return ""
    explicit_map = getattr(commands, "agent_keys", None)
    if isinstance(explicit_map, dict):
        val = explicit_map.get(route_id)
        if isinstance(val, str) and val.strip():
            return val.strip()
    try:
        key = credential_store.load_agent_api_key(route_id)
    except credential_store.CredentialStorageError:
        key = None
    return key.strip() if isinstance(key, str) and key.strip() else ""


def normalize_model(route_id: str, model: str | None) -> str:
    value = str(model or "").strip()
    if value in supported_model_ids(route_id):
        return value
    return default_model_for(route_id)


def _post_generate(key: str, model: str, payload: bytes, *, route_id: str = "gemini_free", timeout: float = 35.0) -> dict[str, Any]:
    path = f"/v1beta/models/{model}:generateContent"
    conn = http.client.HTTPSConnection(GEMINI_HOST, timeout=timeout, context=_SSL_CONTEXT)
    try:
        conn.request(
            "POST",
            path,
            body=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": key,
            },
        )
        reply = conn.getresponse()
        status = reply.status
        headers = {k.lower(): v for k, v in reply.getheaders()}
        raw = reply.read(262_145)
        if status != 200:
            raise classify_gemini_error(status, raw, headers, route_id=route_id)
        if len(raw) > 262_144:
            raise ValueError("Response too large")
        return json.loads(raw.decode("utf-8"))
    except (ProviderError, Unavailable):
        raise
    except (OSError, http.client.HTTPException) as exc:
        raise ProviderError(route_id, "unavailable", "Could not reach Gemini API. Check network access.") from exc
    finally:
        try:
            conn.close()
        except OSError:
            pass


def next_action(
    key: str,
    model: str,
    context: str,
    frame: Any,
    valid,
    *,
    route_id: str = "gemini_free",
    poster=_post_generate,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Request one structured Freefall desktop action from Gemini API with usage metadata."""
    if not key:
        raise ProviderError(route_id, "auth_failed", f"Save an API key for {route_id} in AI Routing.")
    if not valid():
        raise Unavailable("Task interrupted.")
    chosen_model = normalize_model(route_id, model)
    parts: list[dict[str, Any]] = [{"text": context}]
    if frame is not None:
        from utils.freefall.gate import encode_jpeg
        jpeg = encode_jpeg(frame, quality=84, subsampling=0)
        parts.append({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": base64.b64encode(jpeg).decode("ascii"),
            }
        })

    body = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": task_openai.OPENAI_INSTRUCTIONS}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_RESPONSE_SCHEMA,
                "maxOutputTokens": 1536,
                "temperature": 0.1,
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")

    try:
        result = poster(key, chosen_model, body, route_id=route_id)
        if not valid():
            raise Unavailable("Task interrupted.")
        usage_raw = result.get("usageMetadata") if isinstance(result, dict) else None
        in_tok = 0
        out_tok = 0
        if isinstance(usage_raw, dict):
            prompt_tok = int(usage_raw.get("promptTokenCount") or 0)
            cand_tok = usage_raw.get("candidatesTokenCount")
            total_tok = int(usage_raw.get("totalTokenCount") or 0)
            in_tok = max(0, prompt_tok)
            if isinstance(cand_tok, int) and cand_tok >= 0:
                out_tok = cand_tok
            else:
                out_tok = max(0, total_tok - in_tok)
        candidates = result.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            raise ValueError("Missing candidates in Gemini response")
        option = candidates[0]
        finish = option.get("finishReason")
        if finish == "SAFETY":
            raise ProviderError(
                route_id,
                "invalid_response",
                "Gemini declined this screen action.",
                failover_allowed=False,
            )
        if finish and finish != "STOP":
            raise ValueError(f"Unexpected finishReason {finish}")
        raw_text = option["content"]["parts"][-1]["text"]
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object")
        return parsed, {"input_tokens": in_tok, "output_tokens": out_tok}
    except (ProviderError, Unavailable):
        raise
    except (KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
        raise ProviderError(
            route_id,
            "unavailable",
            "No complete desktop action from Gemini. Check API access or try again.",
        ) from exc
