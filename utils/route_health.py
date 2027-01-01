"""Provider error classification, cooldown tracking, and promotional/paid spend ledger.

Strictly distinguishes transient rate limits (HTTP 429 RPM/TPM/RPD, 503/529)
from depleted credits / billing exhaustion / subscription quota exhaustion, and
tracks content-free estimated spend in ``agent-spend.sqlite3``.
"""
from __future__ import annotations

from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
from uuid import uuid4
import time
from typing import Any, Mapping

from utils.agent_routing import MODEL_PRICING_USD_PER_M, ROUTE_IDS, is_paid_route
from utils.command_intents import Unavailable
from utils.config_paths import get_config_dir

MIN_COOLDOWN_S = 15
MAX_COOLDOWN_S = 300
DEFAULT_COOLDOWN_BASE_S = 30
PREFLIGHT_RESERVE_USD = 0.02
LEDGER_ERROR = "Spend tracking unavailable. Paid requests are paused until the local database works again."
PENDING_ERROR = "Unconfirmed paid usage. Check your provider balance before resetting local spend."
BUDGET_ERROR = "Local promotional credit and spending limit reached."
_DB_ERRORS = (OSError, sqlite3.Error, ValueError, TypeError, OverflowError)

_RETRY_IN_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds|m|min|minutes)?", re.I)
_ISO_TS_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))\b")
_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_HUMAN_RESET_RE = re.compile(
    r"\b(?:try again at|resets?(?:\s+at|\s+on)?)\s+"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*|\s+)(\d{4})\s+"
    r"(\d{1,2}):(\d{2})(?:\s*(AM|PM))?(?:\s*(UTC|GMT|Z))?\b",
    re.I,
)


def _parse_human_reset_iso(text: str, *, local_tz=None) -> str:
    """Parse Codex human-readable reset timestamp (e.g. 'try again at Jan 6th, 2027 3:48 AM') to UTC ISO."""
    match = _HUMAN_RESET_RE.search(text or "")
    if not match:
        return ""
    month = _MONTH_MAP.get(match.group(1).lower())
    if not month:
        return ""
    try:
        day = int(match.group(2))
        year = int(match.group(3))
        hour = int(match.group(4))
        minute = int(match.group(5))
        ampm = (match.group(6) or "").upper()
        tz_tok = (match.group(7) or "").upper()
        if ampm == "PM" and hour < 12:
            hour += 12
        elif ampm == "AM" and hour == 12:
            hour = 0
        tz = timezone.utc if tz_tok in ("UTC", "GMT", "Z") else (local_tz or datetime.now().astimezone().tzinfo or timezone.utc)
        dt = datetime(year, month, day, hour, minute, tzinfo=tz)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, OverflowError):
        return ""


class ProviderError(Unavailable):
    """Typed provider failure carrying structured health/failover metadata (never secrets)."""

    def __init__(
        self,
        route_id: str,
        kind: str,
        safe_message: str,
        *,
        retry_after_s: float | None = None,
        reset_iso: str = "",
        failover_allowed: bool = True,
        http_status: int = 0,
    ) -> None:
        super().__init__(safe_message)
        self.route_id = str(route_id or "")
        self.kind = str(kind or "unavailable")
        self.safe_message = str(safe_message or "Provider unavailable.")
        self.retry_after_s = retry_after_s
        self.reset_iso = str(reset_iso or "")
        self.failover_allowed = bool(failover_allowed)
        self.http_status = int(http_status or 0)


def _parse_retry_after(headers: Mapping[str, str] | None, text: str = "") -> float | None:
    if headers:
        lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
        val = lowered.get("retry-after") or lowered.get("x-ratelimit-reset-requests")
        if val:
            try:
                secs = float(val)
                if math.isfinite(secs) and secs >= 0:
                    return secs
            except ValueError:
                pass
            try:
                dt = parsedate_to_datetime(val)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                if delta > 0:
                    return delta
            except (TypeError, ValueError, OverflowError):
                pass
    match = _RETRY_IN_RE.search(text or "")
    if match:
        amount = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit == "ms":
            return amount / 1000.0
        if unit in ("m", "min", "minutes"):
            return amount * 60.0
        return amount
    return None


def _parse_iso_seconds_remaining(reset_iso: str, *, now_utc: datetime | None = None) -> float | None:
    if not reset_iso:
        return None
    try:
        cleaned = reset_iso.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ref = now_utc or datetime.now(timezone.utc)
        return max(0.0, (dt - ref).total_seconds())
    except ValueError:
        return None


def _clamp_cooldown(seconds: float | None, consecutive: int) -> int:
    if seconds is not None and math.isfinite(seconds) and seconds > 0:
        return int(max(MIN_COOLDOWN_S, min(MAX_COOLDOWN_S, math.ceil(seconds))))
    exp = DEFAULT_COOLDOWN_BASE_S * (2 ** max(0, min(4, consecutive - 1)))
    return int(max(MIN_COOLDOWN_S, min(MAX_COOLDOWN_S, exp)))


def _decode_error_json(body_bytes: bytes | str) -> tuple[dict[str, Any], str]:
    raw_text = body_bytes.decode("utf-8", errors="replace") if isinstance(body_bytes, (bytes, bytearray)) else str(body_bytes or "")
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return parsed, raw_text[:1024]
    except ValueError:
        pass
    return {}, raw_text[:1024]


def classify_openai_error(
    status: int,
    body_bytes: bytes | str = b"",
    headers: Mapping[str, str] | None = None,
    *,
    route_id: str = "openai_paid",
) -> ProviderError:
    """Classify OpenAI HTTP errors, strictly separating 429 rate limits from credit exhaustion."""
    data, raw_text = _decode_error_json(body_bytes)
    err = data.get("error") if isinstance(data.get("error"), dict) else {}
    code = str(err.get("code") or "").strip().lower()
    err_type = str(err.get("type") or "").strip().lower()
    msg = str(err.get("message") or raw_text or "")
    low = msg.casefold()
    retry_after = _parse_retry_after(headers, msg)

    if status == 401 or code in ("invalid_api_key", "invalid_authentication"):
        return ProviderError(route_id, "auth_failed", "OpenAI rejected this API key. Check AI Routing.")

    if (
        status == 402
        or code in ("insufficient_quota", "billing_hard_limit_reached", "account_deactivated", "billing_not_active")
        or err_type == "insufficient_quota"
        or any(tok in low for tok in (
            "exceeded your current quota",
            "billing hard limit",
            "credit balance",
            "insufficient_quota",
            "check your plan and billing",
            "billing is not active",
        ))
    ):
        return ProviderError(
            route_id,
            "credit_exhausted",
            "OpenAI API credits or billing limit exhausted.",
        )

    if status == 429 or code == "rate_limit_exceeded" or err_type in ("requests", "tokens", "rate_limit_error"):
        return ProviderError(
            route_id,
            "rate_limited",
            "OpenAI API temporarily rate limited.",
            retry_after_s=retry_after,
        )

    if status == 403:
        return ProviderError(route_id, "auth_failed", "OpenAI API access denied for this key or model.")

    if status in (500, 502, 503, 504, 529):
        return ProviderError(
            route_id,
            "rate_limited",
            f"OpenAI service temporarily unavailable (HTTP {status}).",
            retry_after_s=retry_after or 30.0,
            http_status=status,
        )

    return ProviderError(route_id, "unavailable", f"OpenAI API request failed (HTTP {status}).", http_status=status)


def classify_gemini_error(
    status: int,
    body_bytes: bytes | str = b"",
    headers: Mapping[str, str] | None = None,
    *,
    route_id: str = "gemini_free",
) -> ProviderError:
    """Classify Gemini API HTTP errors, separating RPM/TPM rate limits from billing exhaustion."""
    data, raw_text = _decode_error_json(body_bytes)
    err = data.get("error") if isinstance(data.get("error"), dict) else {}
    err_status = str(err.get("status") or "").strip().upper()
    msg = str(err.get("message") or raw_text or "")
    low = msg.casefold()
    details = err.get("details") if isinstance(err.get("details"), list) else []
    reasons = {
        str(d.get("reason") or "").strip().upper()
        for d in details if isinstance(d, dict)
    }
    quota_text = " ".join(
        str(v.get("quotaMetric") or "") + " " + str(v.get("description") or "")
        for d in details if isinstance(d, dict)
        for v in (d.get("violations") or ()) if isinstance(v, dict)
    ).casefold()
    combined = f"{low} {quota_text}"
    retry_after = _parse_retry_after(headers, msg)

    if (
        status == 402
        or "BILLING_DISABLED" in reasons
        or "ACCOUNT_STATE_INVALID" in reasons
        or any(tok in combined for tok in (
            "billing_disabled",
            "billing account",
            "spend cap",
            "spending cap",
            "billing is disabled",
            "enable billing",
            "credit balance",
            "payment required",
        ))
    ):
        return ProviderError(
            route_id,
            "credit_exhausted",
            "Gemini API billing or credit limit exhausted.",
        )

    if (
        status == 401
        or "API_KEY_INVALID" in reasons
        or "API_KEY_EXPIRED" in reasons
        or "api key not valid" in low
        or "api key expired" in low
    ):
        return ProviderError(route_id, "auth_failed", "Gemini rejected this API key. Check AI Routing.")

    if status == 429 or err_status == "RESOURCE_EXHAUSTED":
        return ProviderError(
            route_id,
            "rate_limited",
            "Gemini API temporarily rate limited.",
            retry_after_s=retry_after,
        )

    if status == 403:
        return ProviderError(route_id, "auth_failed", "Gemini API access denied for this key or model.")

    if status in (500, 502, 503, 504, 529):
        return ProviderError(
            route_id,
            "rate_limited",
            f"Gemini service temporarily unavailable (HTTP {status}).",
            retry_after_s=retry_after or 30.0,
            http_status=status,
        )

    return ProviderError(route_id, "unavailable", f"Gemini API request failed (HTTP {status}).", http_status=status)


def classify_codex_error(returncode: int, detail: str = "") -> ProviderError:
    low = str(detail or "").casefold()
    iso_match = _ISO_TS_RE.search(detail or "")
    reset_iso = iso_match.group(1) if iso_match else _parse_human_reset_iso(detail or "")
    retry_after = _parse_retry_after(None, detail)

    if any(tok in low for tok in ("not logged in", "login required", "unauthorized", "401", "sign in")):
        return ProviderError("openai_sub", "auth_failed", "Sign in to Codex CLI to use OpenAI Subscription.")
    if (
        "not supported when using codex" in low
        or ("model" in low and "not supported" in low and ("codex" in low or "chatgpt" in low))
    ):
        return ProviderError(
            "openai_sub",
            "unavailable",
            "Selected model is not supported on Codex subscription. Choose GPT-6.1 Terra, GPT-6.2 Sol, or GPT-6.3 Astra.",
        )
    if any(tok in low for tok in ("usage limit", "limit reached", "quota exceeded", "quota exhausted", "weekly limit", "5-hour limit")):
        return ProviderError(
            "openai_sub",
            "quota_exhausted",
            "OpenAI Subscription (Codex) usage quota reached.",
            reset_iso=reset_iso,
        )
    if any(tok in low for tok in ("rate limit", "too many requests", "429", "503", "502", "overloaded", "timed out", "timeout")):
        return ProviderError(
            "openai_sub",
            "rate_limited",
            "OpenAI Subscription (Codex) temporarily rate limited.",
            retry_after_s=retry_after,
        )
    return ProviderError("openai_sub", "unavailable", f"OpenAI Subscription (Codex) unavailable (exit {returncode}).")


def classify_agy_error(
    returncode: int,
    detail: str = "",
    *,
    quota_pct: int | None = None,
    reset_iso: str = "",
) -> ProviderError:
    low = str(detail or "").casefold()
    if not reset_iso:
        iso_match = _ISO_TS_RE.search(detail or "")
        if iso_match:
            reset_iso = iso_match.group(1)
    retry_after = _parse_retry_after(None, detail)

    if any(tok in low for tok in ("not logged in", "sign in", "login required", "signed out", "401")):
        return ProviderError("antigravity_sub", "auth_failed", "Sign in to the Antigravity CLI.")
    if quota_pct == 0 or any(tok in low for tok in ("quota", "limit reached", "five hour limit", "exhausted")):
        return ProviderError(
            "antigravity_sub",
            "quota_exhausted",
            "Antigravity Subscription quota reached.",
            reset_iso=reset_iso,
        )
    if any(tok in low for tok in ("rate limit", "429", "503", "502", "timed out", "timeout")):
        return ProviderError(
            "antigravity_sub",
            "rate_limited",
            "Antigravity Subscription temporarily rate limited.",
            retry_after_s=retry_after,
        )
    return ProviderError("antigravity_sub", "unavailable", f"Antigravity CLI unavailable (exit {returncode}).")


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_USD_PER_M.get(str(model or "").strip(), (2.0, 10.0))
    in_tok = max(0, int(input_tokens or 0))
    out_tok = max(0, int(output_tokens or 0))
    return round((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0, 6)


def promo_remaining_usd(
    promo_credit_usd: float,
    promo_expiry: str,
    promo_used_usd: float,
    *,
    today: date | None = None,
) -> float:
    credit = max(0.0, float(promo_credit_usd or 0.0))
    if credit <= 0.0:
        return 0.0
    expiry_str = str(promo_expiry or "").strip()
    if expiry_str:
        try:
            exp = date.fromisoformat(expiry_str)
            ref = today or datetime.now(timezone.utc).date()
            if ref > exp:
                return 0.0
        except ValueError:
            return 0.0
    return max(0.0, round(credit - max(0.0, float(promo_used_usd or 0.0)), 6))


class SpendLedger:
    """Content-free persistent SQLite estimated spend & promotional credit ledger."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._active: set[str] = set()

    def _db_path(self) -> Path:
        return self._path if self._path is not None else (get_config_dir() / "agent-spend.sqlite3")

    def _ensure_table(self, db: sqlite3.Connection) -> None:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS route_spend (
                route_id TEXT PRIMARY KEY,
                promo_used_usd REAL NOT NULL DEFAULT 0.0,
                billed_used_usd REAL NOT NULL DEFAULT 0.0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                calls INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL DEFAULT ''
            )
            """
        )

        # One outstanding request per paid route. A crash or failed settlement
        # leaves the ticket in SQLite, so a restart cannot silently lose usage.
        db.execute("CREATE TABLE IF NOT EXISTS route_pending (route_id TEXT PRIMARY KEY, ticket TEXT NOT NULL)")

    @contextmanager
    def _connection(self, *, write=False):
        path = self._db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, closing(sqlite3.connect(path, timeout=0.05)) as db, db:
            if write:
                db.execute("BEGIN IMMEDIATE")
            self._ensure_table(db)
            yield db

    @staticmethod
    def _totals(db, route_id):
        row = db.execute(
            "SELECT promo_used_usd, billed_used_usd, input_tokens, output_tokens, calls "
            "FROM route_spend WHERE route_id = ?", (route_id,),
        ).fetchone()
        if row is None:
            return 0.0, 0.0, 0, 0, 0
        if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in row):
            raise ValueError("Invalid spend totals")
        if any(type(x) is not int for x in row[2:]):
            raise ValueError("Invalid usage counters")
        return row

    def snapshot(self, route_id: str, route_cfg: Mapping[str, Any], *, today: date | None = None) -> dict[str, Any]:
        error = ""
        try:
            with self._connection() as db:
                promo_used, billed_used, in_tok, out_tok, calls = self._totals(db, route_id)
                pending = db.execute("SELECT ticket FROM route_pending WHERE route_id=?", (route_id,)).fetchone()
                if pending and pending[0] not in self._active:
                    error = PENDING_ERROR
        except _DB_ERRORS:
            error = LEDGER_ERROR
            promo_used, billed_used, in_tok, out_tok, calls = (0.0, 0.0, 0, 0, 0)
        promo_credit = float(route_cfg.get("promo_credit_usd") or 0.0)
        promo_expiry = str(route_cfg.get("promo_expiry") or "")
        promo_rem = promo_remaining_usd(promo_credit, promo_expiry, promo_used, today=today)
        paid = is_paid_route(route_id)
        limit = max(0.0, float(route_cfg.get("spending_limit_usd") or 0.0))
        budget_usage_pct = int(round(100.0 * billed_used / limit)) if (paid and limit > 0.0) else 0
        ratio = (billed_used / limit) if (paid and limit > 0.0) else 0.0
        budget_warning = bool(paid and limit > 0.0 and promo_rem <= 0.01 and 0.80 <= ratio < 1.0)
        promo_days_left = -1
        expiry_clean = promo_expiry.strip()
        if promo_rem > 0.01 and expiry_clean:
            try:
                exp = date.fromisoformat(expiry_clean)
                ref = today or datetime.now(timezone.utc).date()
                delta_days = (exp - ref).days
                if delta_days >= 0:
                    promo_days_left = int(delta_days)
            except ValueError:
                promo_days_left = -1
        promo_expiring_soon = bool(promo_rem > 0.01 and 0 <= promo_days_left <= 7)
        return {
            "ledgerAvailable": not error,
            "ledgerError": error,
            "pendingSpend": error == PENDING_ERROR,
            "promoRemainingUsd": round(promo_rem, 6) if not error else 0.0,
            "promoUsedUsd": round(promo_used, 4),
            "billedSpendUsd": round(billed_used, 6),
            "estimatedSpendUsd": round(promo_used + billed_used, 4),
            "calls": calls,
            "inputTokens": in_tok,
            "outputTokens": out_tok,
            "budgetUsagePct": budget_usage_pct,
            "budgetWarning": budget_warning,
            "promoDaysLeft": promo_days_left,
            "promoExpiringSoon": promo_expiring_soon,
        }

    def check_budget(
        self,
        route_id: str,
        route_cfg: Mapping[str, Any],
        *,
        reserve_usd: float = PREFLIGHT_RESERVE_USD,
        today: date | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        summary = self.snapshot(route_id, route_cfg, today=today)
        if not is_paid_route(route_id):
            return True, summary
        if not summary["ledgerAvailable"]:
            return False, summary
        promo_rem = float(summary["promoRemainingUsd"])
        billed_used = float(summary["billedSpendUsd"])
        limit = max(0.0, float(route_cfg.get("spending_limit_usd") or 0.0))
        if promo_rem >= reserve_usd:
            return True, summary
        needed_billed = max(0.0, reserve_usd - promo_rem)
        if billed_used + needed_billed > limit + 1e-9:
            return False, summary
        return True, summary

    def _book(self, db, route_id, model, in_tok, out_tok, route_cfg, today):
        cost = estimate_cost_usd(model, in_tok, out_tok) if is_paid_route(route_id) else 0.0
        promo, billed, inputs, outputs, calls = self._totals(db, route_id)
        remaining = promo_remaining_usd(route_cfg.get("promo_credit_usd", 0.0),
                                        route_cfg.get("promo_expiry", ""), promo, today=today)
        from_promo = min(cost, remaining)
        db.execute(
            "INSERT OR REPLACE INTO route_spend "
            "(route_id, promo_used_usd, billed_used_usd, input_tokens, output_tokens, calls, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (route_id, round(promo + from_promo, 6), round(billed + cost - from_promo, 6),
             inputs + in_tok, outputs + out_tok, calls + 1, datetime.now(timezone.utc).isoformat()),
        )

    def record_usage(self, route_id, model, input_tokens, output_tokens, route_cfg, *, today=None):
        try:
            with self._connection(write=True) as db:
                self._book(db, route_id, model, max(0, int(input_tokens)), max(0, int(output_tokens)), route_cfg, today)
        except _DB_ERRORS:
            if is_paid_route(route_id):
                raise ProviderError(route_id, "ledger_unavailable", LEDGER_ERROR, failover_allowed=False) from None
        return self.snapshot(route_id, route_cfg, today=today)

    def paid_request(self, route_id, model, route_cfg, send, extract_usage, *,
                     reserve_usd=PREFLIGHT_RESERVE_USD, valid=None):
        """Authorize and settle one HTTP request, before parsing or acting on its answer."""
        if not is_paid_route(route_id) or not route_cfg.get("paid_opt_in"):
            raise ProviderError(route_id, "auth_failed", "Enable Paid Opt-In before sending.", failover_allowed=False)
        ticket = uuid4().hex
        today = datetime.now(timezone.utc).date()
        try:
            with self._lock:
                with self._connection(write=True) as db:
                    if db.execute("SELECT 1 FROM route_pending WHERE route_id=?", (route_id,)).fetchone():
                        raise ProviderError(route_id, "ledger_unavailable", PENDING_ERROR)
                    promo, billed, *_ = self._totals(db, route_id)
                    remaining = promo_remaining_usd(route_cfg.get("promo_credit_usd", 0),
                                                    route_cfg.get("promo_expiry", ""), promo, today=today)
                    limit = float(route_cfg.get("spending_limit_usd") or 0.0)
                    if not math.isfinite(limit) or limit < 0 or not math.isfinite(reserve_usd) or reserve_usd <= 0:
                        raise ValueError("Invalid spending limit")
                    if max(0.0, limit - billed) + remaining + 1e-9 < reserve_usd:
                        raise ProviderError(route_id, "budget_reached", BUDGET_ERROR)
                    db.execute("INSERT INTO route_pending VALUES (?, ?)", (route_id, ticket))
                self._active.add(ticket)
        except _DB_ERRORS:
            raise ProviderError(route_id, "ledger_unavailable", LEDGER_ERROR) from None

        def settle(usage=None):
            try:
                with self._connection(write=True) as db:
                    removed = db.execute("DELETE FROM route_pending WHERE route_id=? AND ticket=?", (route_id, ticket))
                    if removed.rowcount != 1:
                        raise ValueError("Missing spending ticket")
                    if usage is not None:
                        incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
                        if type(incoming) is not int or type(outgoing) is not int or incoming <= 0 or outgoing < 0:
                            raise ValueError("Incomplete provider usage")
                        self._book(db, route_id, model, incoming, outgoing, route_cfg, today)
            except _DB_ERRORS:
                raise ProviderError(route_id, "ledger_unavailable", PENDING_ERROR, failover_allowed=False) from None

        # Never keep the SQLite transaction or a UI lock open during network I/O.
        try:
            if valid is not None and not valid():
                settle()
                raise Unavailable("Task interrupted.")
            try:
                response = send()
            except Exception as error:
                # An explicit rejection costs nothing. A lost connection can leave
                # billing unknown, so its durable ticket must survive the exception.
                if (getattr(error, "http_status", 0) or getattr(error, "status", 0) == 400
                        or getattr(error, "kind", "") in ("auth_failed", "rate_limited", "credit_exhausted")):
                    settle()
                raise
            settle(extract_usage(response))
            return response
        finally:
            with self._lock:
                self._active.discard(ticket)

    def reset_spend(self, route_id: str) -> None:
        try:
            with self._connection(write=True) as db:
                row = db.execute("SELECT ticket FROM route_pending WHERE route_id=?", (route_id,)).fetchone()
                if row and row[0] in self._active:
                    raise ProviderError(route_id, "ledger_unavailable", "Finish the current request before resetting.")
                db.execute("DELETE FROM route_pending WHERE route_id = ?", (route_id,))
                db.execute("DELETE FROM route_spend WHERE route_id = ?", (route_id,))
        except _DB_ERRORS:
            raise ProviderError(route_id, "ledger_unavailable", LEDGER_ERROR, failover_allowed=False) from None


@dataclass
class _RouteState:
    status: str = "ready"
    cooldown_until: float = 0.0
    consecutive_rate_limits: int = 0
    last_error: str = ""
    reset_iso: str = ""
    quota_remaining_pct: int = -1
    ewma_latency_ms: float = 0.0
    last_latency_ms: int = 0
    recent_outcomes: deque = field(default_factory=lambda: deque(maxlen=20))


class RouteHealthTracker:
    """Thread-safe health, cooldown, quota, and spend coordinator across all 5 routes."""

    def __init__(self, *, ledger: SpendLedger | None = None, clock=time.monotonic) -> None:
        self.ledger = ledger or SpendLedger()
        self._clock = clock
        self._lock = threading.RLock()
        self._states: dict[str, _RouteState] = {rid: _RouteState() for rid in ROUTE_IDS}

    def _state(self, route_id: str) -> _RouteState:
        if route_id not in self._states:
            self._states[route_id] = _RouteState()
        return self._states[route_id]

    def set_quota_info(self, route_id: str, remaining_pct: int, reset_iso: str = "") -> None:
        with self._lock:
            st = self._state(route_id)
            st.quota_remaining_pct = int(max(-1, min(100, remaining_pct)))
            if reset_iso:
                st.reset_iso = str(reset_iso)
            if remaining_pct == 0:
                st.status = "quota_exhausted"
                st.last_error = "Subscription quota reached (0% remaining)."
                rem_s = _parse_iso_seconds_remaining(st.reset_iso)
                if rem_s and rem_s > 0:
                    st.cooldown_until = self._clock() + rem_s
            elif remaining_pct > 0 and st.status == "quota_exhausted":
                st.status = "ready"
                st.cooldown_until = 0.0
                st.last_error = ""

    def record_success(self, route_id: str, *, latency_ms: int | float | None = None) -> None:
        with self._lock:
            st = self._state(route_id)
            st.status = "ready"
            st.cooldown_until = 0.0
            st.consecutive_rate_limits = 0
            st.last_error = ""
            st.recent_outcomes.append(True)
            if latency_ms is not None:
                try:
                    raw_ms = float(latency_ms)
                except (TypeError, ValueError):
                    raw_ms = 0.0
                if math.isfinite(raw_ms) and raw_ms > 0.0:
                    ms = max(1, int(round(raw_ms)))
                    st.last_latency_ms = ms
                    st.ewma_latency_ms = (
                        float(ms) if st.ewma_latency_ms <= 0.0 else (0.35 * ms + 0.65 * st.ewma_latency_ms)
                    )

    def record_error(self, route_id: str, error: ProviderError) -> int:
        """Record a typed ProviderError; return cooldown seconds applied (0 if non-timed)."""
        with self._lock:
            now = self._clock()
            st = self._state(route_id)
            st.recent_outcomes.append(False)
            st.last_error = error.safe_message[:180]
            if error.reset_iso:
                st.reset_iso = error.reset_iso

            if error.kind == "rate_limited":
                st.consecutive_rate_limits += 1
                delay = _clamp_cooldown(error.retry_after_s, st.consecutive_rate_limits)
                st.status = "cooldown"
                st.cooldown_until = now + delay
                return delay

            if error.kind == "credit_exhausted":
                st.status = "credit_exhausted"
                st.cooldown_until = 0.0
                st.consecutive_rate_limits = 0
                return 0

            if error.kind == "quota_exhausted":
                st.status = "quota_exhausted"
                rem_s = _parse_iso_seconds_remaining(error.reset_iso)
                if rem_s and rem_s > 0:
                    st.cooldown_until = now + rem_s
                    return int(math.ceil(rem_s))
                st.cooldown_until = 0.0
                return 0

            if error.kind in ("budget_reached", "ledger_unavailable"):
                st.status = error.kind
                st.cooldown_until = 0.0
                return 0

            if error.kind == "auth_failed":
                st.status = "auth_failed"
                st.cooldown_until = 0.0
                return 0

            # Transient unavailable / network error gets a short auto-recovering cooldown.
            st.status = "unavailable"
            st.cooldown_until = now + DEFAULT_COOLDOWN_BASE_S
            return DEFAULT_COOLDOWN_BASE_S

    def preflight_budget(self, route_id: str, route_cfg: Mapping[str, Any], *, today: date | None = None) -> None:
        if not is_paid_route(route_id):
            return
        ok, summary = self.ledger.check_budget(route_id, route_cfg, today=today)
        if not ok:
            err = ProviderError(
                route_id,
                "ledger_unavailable" if summary["ledgerError"] else "budget_reached",
                summary["ledgerError"] or BUDGET_ERROR,
            )
            self.record_error(route_id, err)
            raise err

    def reset_cooldown(self, route_id: str) -> None:
        with self._lock:
            st = self._state(route_id)
            st.status = "ready"
            st.cooldown_until = 0.0
            st.consecutive_rate_limits = 0
            st.last_error = ""

    def reset_spend(self, route_id: str) -> None:
        self.ledger.reset_spend(route_id)
        with self._lock:
            st = self._state(route_id)
            if st.status in ("budget_reached", "ledger_unavailable"):
                st.status = "ready"
                st.last_error = ""

    def effective_status(
        self,
        route_id: str,
        route_cfg: Mapping[str, Any],
        *,
        has_credential: bool = True,
        today: date | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            st = self._state(route_id)
            if st.status in ("cooldown", "unavailable", "quota_exhausted") and st.cooldown_until > 0:
                if now >= st.cooldown_until:
                    st.status = "ready"
                    st.cooldown_until = 0.0
                    st.last_error = ""
            status = st.status
            cooldown_rem = max(0, int(math.ceil(st.cooldown_until - now))) if st.cooldown_until > now else 0
            last_error = st.last_error
            quota_pct = st.quota_remaining_pct
            reset_iso = st.reset_iso
            avg_latency_ms = int(round(st.ewma_latency_ms)) if st.ewma_latency_ms > 0.0 else 0
            last_latency_ms = int(st.last_latency_ms) if st.last_latency_ms > 0 else 0
            total_outcomes = len(st.recent_outcomes)
            recent_successes = sum(1 for ok_item in st.recent_outcomes if ok_item)
            recent_failures = total_outcomes - recent_successes
            success_rate_pct = -1 if total_outcomes == 0 else int(round(100.0 * recent_successes / total_outcomes))

        if (is_paid_route(route_id) and route_cfg.get("paid_opt_in") and has_credential
                and status in ("ready", "budget_reached", "ledger_unavailable")):
            ok, summary = self.ledger.check_budget(route_id, route_cfg, today=today)
            if not ok:
                status = "ledger_unavailable" if summary["ledgerError"] else "budget_reached"
                last_error = summary["ledgerError"] or BUDGET_ERROR
            elif status != "ready":
                with self._lock:
                    st = self._state(route_id)
                    if st.status == status:
                        st.status, st.last_error = "ready", ""
                status, last_error = "ready", ""

        return {
            "status": status,
            "cooldownRemainingS": cooldown_rem,
            "lastError": last_error,
            "quotaRemainingPct": quota_pct,
            "quotaResetIso": reset_iso,
            "avgLatencyMs": avg_latency_ms,
            "lastLatencyMs": last_latency_ms,
            "successRatePct": success_rate_pct,
            "recentSuccesses": recent_successes,
            "recentFailures": recent_failures,
        }


def status_display_label(
    status: str,
    *,
    enabled: bool,
    paid: bool,
    paid_opt_in: bool,
    has_credential: bool,
    cooldown_s: int = 0,
    auth_kind: str = "",
    probing: bool = False,
    cli_installed: bool = True,
) -> str:
    if paid and not paid_opt_in:
        return "Opt-in required"
    if not enabled:
        return "Disabled"
    if probing and auth_kind in ("cli_codex", "cli_agy"):
        return "Checking..."
    if not has_credential:
        if auth_kind == "api_key":
            return "Key needed"
        if auth_kind in ("cli_codex", "cli_agy"):
            return "CLI not installed" if not cli_installed else "Not signed in"
        return "Not signed in" if not paid else "Key needed"
    if status == "cooldown":
        return f"Rate limited · {cooldown_s}s" if cooldown_s > 0 else "Rate limited"
    if status == "credit_exhausted":
        return "Credits exhausted"
    if status == "quota_exhausted":
        return "Quota exhausted"
    if status == "tier_unconfirmed":
        return "Check free tier"
    if status == "ledger_unavailable":
        return "Spend tracking blocked"
    if status == "budget_reached":
        return "Spend limit reached"
    if status == "auth_failed":
        return "Auth error"
    if status == "unavailable":
        return f"Unavailable · {cooldown_s}s" if cooldown_s > 0 else "Unavailable"
    return "Ready"
