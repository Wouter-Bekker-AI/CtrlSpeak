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
import threading
import time
from typing import Any
from urllib.parse import quote

from utils import credential_store, task_openai
from utils.agent_routing import default_model_for, supported_model_ids
from utils.command_intents import Unavailable
from utils.route_health import ProviderError, classify_gemini_error

GEMINI_HOST = "generativelanguage.googleapis.com"
_SSL_CONTEXT = ssl.create_default_context()
_PACE_JPEG = {
    "quick": (74, 2),
    "balanced": (80, 2),
    "precise": (86, 0),
}
_PACE_THINKING = {
    "quick": {"thinkingBudget": 0},
    "balanced": {"thinkingBudget": 512},
    "precise": None,
}
_UNSUPPORTED_THINKING_MODELS: set[str] = set()
_THINKING_LOCK = threading.Lock()
_TRANSIENT_RETRY_STATUSES = frozenset({502, 503, 504})
_TRANSIENT_RETRY_DELAY_S = 0.8


def _is_transient_5xx(exc: ProviderError) -> bool:
    if getattr(exc, "http_status", 0) in _TRANSIENT_RETRY_STATUSES:
        return True
    msg = str(getattr(exc, "safe_message", "") or "")
    return any(f"HTTP {code}" in msg for code in (502, 503, 504))


def _sleep_interruptible(seconds: float, valid) -> bool:
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        if not valid():
            return False
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return True
        time.sleep(min(0.05, rem))


class _RejectedGeminiOptionError(Exception):
    def __init__(self, status: int, detail: str, raw: bytes, headers: dict[str, str]):
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.raw = raw
        self.headers = headers


class _GeminiKeepAlivePool:
    """Thread-safe single reusable HTTPS/1.1 connection to generativelanguage.googleapis.com."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conn: http.client.HTTPSConnection | None = None

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except OSError:
                    pass
                self._conn = None

    def request(
        self,
        method: str,
        path: str,
        key: str,
        *,
        body: bytes | None = None,
        timeout: float = 35.0,
    ) -> tuple[int, bytes, dict[str, str]]:
        headers = {
            "x-goog-api-key": key,
            "Connection": "keep-alive",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        with self._lock:
            for reuse_attempt in range(2):
                reused = self._conn is not None
                if self._conn is None:
                    self._conn = http.client.HTTPSConnection(
                        GEMINI_HOST, timeout=timeout, context=_SSL_CONTEXT
                    )
                else:
                    self._conn.timeout = timeout
                try:
                    self._conn.request(method, path, body=body, headers=headers)
                    reply = self._conn.getresponse()
                    status = reply.status
                    resp_headers = {k.lower(): v for k, v in reply.getheaders()}
                    raw = reply.read(262_145)
                    if reply.will_close:
                        self._conn.close()
                        self._conn = None
                    return status, raw, resp_headers
                except (OSError, http.client.HTTPException):
                    try:
                        if self._conn is not None:
                            self._conn.close()
                    except OSError:
                        pass
                    self._conn = None
                    if method == "GET" and reused and reuse_attempt == 0:
                        continue
                    raise
        raise http.client.HTTPException("Connection failed")

    def post(self, key: str, path: str, payload: bytes, *, timeout: float = 35.0) -> tuple[int, bytes, dict[str, str]]:
        return self.request("POST", path, key, body=payload, timeout=timeout)

    def get(self, key: str, path: str, *, timeout: float = 10.0) -> tuple[int, bytes, dict[str, str]]:
        return self.request("GET", path, key, body=None, timeout=timeout)


_POOL = _GeminiKeepAlivePool()

# Gemini generateContent responseSchema uses OpenAPI 3.0 subset (`nullable: True`).
GEMINI_ANNOTATION_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["kind"],
    "properties": {
        "kind": {"type": "string", "enum": ["box", "arrow", "callout", "circle", "step", "erase", "clear"]},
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
        "stepNumber": {"type": "integer", "nullable": True},
        "spotlight": {"type": "boolean", "nullable": True},
        "pin": {"type": "boolean", "nullable": True},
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


def active_free_key(commands) -> str:
    key = resolve_gemini_key("gemini_free", commands)
    decision = getattr(commands, "decision", None)
    if not key and getattr(decision, "enabled", False):
        key = str(getattr(decision, "_key", "") or "").strip()
    return key


def require_free_confirmation(key: str) -> None:
    if not credential_store.gemini_free_confirmed(key):
        raise ProviderError("gemini_free", "tier_unconfirmed",
                            "Confirm this key’s Free Tier project under AI Providers first.", failover_allowed=False)


def normalize_model(route_id: str, model: str | None) -> str:
    value = str(model or "").strip()
    if value in supported_model_ids(route_id):
        return value
    return default_model_for(route_id)


def _post_generate(key: str, model: str, payload: bytes, *, route_id: str = "gemini_free", timeout: float = 35.0) -> dict[str, Any]:
    path = f"/v1beta/models/{quote(model, safe='')}:generateContent"
    try:
        status, raw, headers = _POOL.post(key, path, payload, timeout=timeout)
        if status == 400:
            detail = raw.decode("utf-8", errors="replace")[:512]
            if "thinking" in detail.casefold():
                raise _RejectedGeminiOptionError(status, detail, raw, headers)
            raise classify_gemini_error(status, raw, headers, route_id=route_id)
        if status != 200:
            raise classify_gemini_error(status, raw, headers, route_id=route_id)
        if len(raw) > 262_144:
            raise ValueError("Response too large")
        return json.loads(raw.decode("utf-8"))
    except (ProviderError, Unavailable, _RejectedGeminiOptionError):
        raise
    except (OSError, http.client.HTTPException) as exc:
        raise ProviderError(route_id, "unavailable", "Could not reach Gemini API. Check network access.") from exc


def test_connection(
    key: str,
    model: str,
    *,
    route_id: str = "gemini_free",
    timeout: float = 10.0,
    getter=None,
) -> tuple[bool, str, int]:
    """Zero-token read-only Gemini model metadata probe via GET /v1beta/models/<model>."""
    if not key:
        raise ProviderError(route_id, "auth_failed", "Key needed.")
    chosen_model = normalize_model(route_id, model)
    path = f"/v1beta/models/{quote(chosen_model, safe='')}"
    t0 = time.perf_counter()
    try:
        if getter is not None:
            status, raw, headers = getter(key, path, timeout=timeout)
        else:
            status, raw, headers = _POOL.get(key, path, timeout=timeout)
    except (OSError, http.client.HTTPException) as exc:
        raise ProviderError(route_id, "unavailable", "Could not reach Gemini API. Check network access.") from exc
    elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
    if status == 200:
        try:
            meta = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
        except ValueError:
            meta = {}
        if not isinstance(meta, dict) or meta.get("name") != "models/" + chosen_model:
            raise ProviderError(route_id, "invalid_response", "Google did not identify the selected model.")
        methods = meta.get("supportedGenerationMethods")
        if not isinstance(methods, list) or "generateContent" not in methods:
            raise ProviderError(
                route_id,
                "unavailable",
                f"Model {chosen_model} does not support generateContent. Choose a current Gemini model.",
            )
        desc = str(meta.get("description") or "").casefold()
        if meta.get("deprecated") is True or "deprecated" in desc or "discontinued" in desc:
            raise ProviderError(
                route_id,
                "unavailable",
                f"Model {chosen_model} is deprecated. Choose a current Gemini model.",
            )
        return True, f"Model listed · {elapsed_ms} ms", elapsed_ms
    if status == 404:
        raise ProviderError(route_id, "unavailable", f"Model {chosen_model} not accessible on this Gemini key.")
    raise classify_gemini_error(status, raw, headers, route_id=route_id)


def test_generation(key, model, *, route_id, ledger, config, valid):
    """One explicit, bounded text generation. No screen, task, credentials or history in the body."""
    if route_id not in ("gemini_free", "gemini_paid") or not key:
        raise ProviderError(route_id, "auth_failed", "Gemini key needed.")
    if route_id == "gemini_free":
        require_free_confirmation(key)
    if not valid():
        raise Unavailable("The route changed. Test the new settings.")
    chosen = normalize_model(route_id, model)
    payload = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": "Reply with exactly OK."}]}],
        "generationConfig": {"maxOutputTokens": 64},
    }).encode()
    started = time.perf_counter()

    def send():
        return _post_generate(key, chosen, payload, route_id=route_id, timeout=15.0)

    if route_id == "gemini_paid":
        reply = ledger.paid_request(route_id, chosen, config, send, extract_usage, valid=valid)
    else:
        reply = send()
        usage = extract_usage(reply)
        ledger.record_usage(route_id, chosen, usage["input_tokens"], usage["output_tokens"], config)
    elapsed = max(1, int(round((time.perf_counter() - started) * 1000)))
    try:
        candidate = reply["candidates"][0]
        parts = candidate["content"]["parts"]
        answer = "".join(part["text"] for part in parts if not part.get("thought"))
        if candidate.get("finishReason") != "STOP" or answer.strip().casefold() != "ok":
            raise ValueError
    except (TypeError, KeyError, IndexError, AttributeError, ValueError):
        raise ProviderError(route_id, "invalid_response", "No complete OK reply. Check the model and quota.") from None
    return True, f"Generated OK · {elapsed} ms", elapsed


def _build_body(parts: list[dict[str, Any]], *, thinking_config: dict[str, Any] | None) -> bytes:
    gen_cfg: dict[str, Any] = {
        "responseMimeType": "application/json",
        "responseSchema": GEMINI_RESPONSE_SCHEMA,
        "maxOutputTokens": 1536,
        "temperature": 0.1,
    }
    if thinking_config is not None:
        gen_cfg["thinkingConfig"] = dict(thinking_config)
    return json.dumps(
        {
            "systemInstruction": {"parts": [{"text": task_openai.OPENAI_INSTRUCTIONS}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        },
        ensure_ascii=False,
    ).encode("utf-8")


def extract_usage(result):
    """Include thinking tokens, even when candidatesTokenCount is present."""
    meta = result.get("usageMetadata") if isinstance(result, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    incoming = meta.get("promptTokenCount")
    total = meta.get("totalTokenCount")
    candidates = meta.get("candidatesTokenCount")
    thoughts = meta.get("thoughtsTokenCount", 0)
    if type(incoming) is not int or incoming <= 0:
        return {"input_tokens": 0, "output_tokens": 0}
    outgoing = total - incoming if type(total) is int and total >= incoming else -1
    if type(candidates) is int and candidates >= 0 and type(thoughts) is int and thoughts >= 0:
        outgoing = max(outgoing, candidates + thoughts)
    if outgoing < 0:
        return {"input_tokens": 0, "output_tokens": 0}
    return {"input_tokens": incoming, "output_tokens": outgoing}


def next_action(
    key: str,
    model: str,
    context: str,
    frame: Any,
    valid,
    *,
    route_id: str = "gemini_free",
    pace: str = "balanced",
    poster=_post_generate,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Request one structured Freefall desktop action from Gemini API with usage metadata."""
    if not key:
        raise ProviderError(route_id, "auth_failed", f"Save an API key for {route_id} in AI Routing.")
    if not valid():
        raise Unavailable("Task interrupted.")
    chosen_model = normalize_model(route_id, model)
    pace_key = str(pace or "balanced").strip().lower()
    quality, subsampling = _PACE_JPEG.get(pace_key, _PACE_JPEG["balanced"])
    parts: list[dict[str, Any]] = [{"text": context}]
    if frame is not None:
        from utils.freefall.gate import encode_jpeg
        jpeg = encode_jpeg(frame, quality=quality, subsampling=subsampling)
        parts.append({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": base64.b64encode(jpeg).decode("ascii"),
            }
        })

    desired_thinking = _PACE_THINKING.get(pace_key, _PACE_THINKING["balanced"])
    with _THINKING_LOCK:
        if chosen_model in _UNSUPPORTED_THINKING_MODELS:
            desired_thinking = None

    try:
        thinking_cfg = desired_thinking
        thinking_retried = False
        transient_retried = False
        while True:
            body = _build_body(parts, thinking_config=thinking_cfg)
            try:
                result = poster(key, chosen_model, body, route_id=route_id)
                break
            except _RejectedGeminiOptionError as exc:
                if not thinking_retried and thinking_cfg is not None:
                    with _THINKING_LOCK:
                        _UNSUPPORTED_THINKING_MODELS.add(chosen_model)
                    thinking_cfg = None
                    thinking_retried = True
                    if not valid():
                        raise Unavailable("Task interrupted.")
                    continue
                raise classify_gemini_error(exc.status, exc.raw, exc.headers, route_id=route_id) from None
            except ProviderError as exc:
                if not transient_retried and _is_transient_5xx(exc):
                    transient_retried = True
                    if not _sleep_interruptible(_TRANSIENT_RETRY_DELAY_S, valid):
                        raise Unavailable("Task interrupted.") from None
                    continue
                raise
        if not valid():
            raise Unavailable("Task interrupted.")
        usage = extract_usage(result)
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
        return parsed, usage
    except (ProviderError, Unavailable):
        raise
    except (KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
        raise ProviderError(
            route_id,
            "unavailable",
            "No complete desktop action from Gemini. Check API access or try again.",
        ) from exc
