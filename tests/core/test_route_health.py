"""Headless unit tests for rate-limit vs credit-exhaustion classification & promo/spend ledger (`utils/route_health.py`)."""
from __future__ import annotations

from datetime import date
import json
import pytest

from utils import agent_routing as routing, route_health as rh

pytestmark = pytest.mark.core_headless


def test_openai_429_rate_limit_is_distinct_from_insufficient_quota_credit_exhaustion():
    # 1. Transient RPM/TPM rate limit with Retry-After -> rate_limited (NOT credit_exhausted!)
    rl_body = json.dumps({
        "error": {
            "message": "Rate limit reached for gpt-6.1-terra in organization: Limit 500 RPM. Please try again in 42s.",
            "type": "requests",
            "code": "rate_limit_exceeded",
        }
    }).encode("utf-8")
    rl_err = rh.classify_openai_error(429, rl_body, {"Retry-After": "45"}, route_id="openai_paid")
    assert rl_err.kind == "rate_limited"
    assert rl_err.retry_after_s == 45.0
    assert rl_err.failover_allowed is True

    # 2. Depleted credits / billing hard limit -> credit_exhausted!
    quota_body = json.dumps({
        "error": {
            "message": "You exceeded your current quota, please check your plan and billing details.",
            "type": "insufficient_quota",
            "code": "insufficient_quota",
        }
    }).encode("utf-8")
    q_err = rh.classify_openai_error(429, quota_body, {}, route_id="openai_paid")
    assert q_err.kind == "credit_exhausted"
    assert q_err.failover_allowed is True

    hard_cap_body = json.dumps({"error": {"code": "billing_hard_limit_reached", "message": "Hard limit reached"}}).encode("utf-8")
    assert rh.classify_openai_error(429, hard_cap_body).kind == "credit_exhausted"
    assert rh.classify_openai_error(401, b'{"error":{"code":"invalid_api_key"}}').kind == "auth_failed"


def test_gemini_429_rpm_rate_limit_is_distinct_from_billing_disabled():
    # 1. Per-minute free-tier rate limit -> rate_limited (temporary cooldown!)
    rpm_body = json.dumps({
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "Quota exceeded for quota metric 'Generate Content API requests per minute'. Please try again in 28s.",
            "details": [{"violations": [{"quotaMetric": "requests_per_minute"}]}],
        }
    }).encode("utf-8")
    err_rpm = rh.classify_gemini_error(429, rpm_body, {}, route_id="gemini_free")
    assert err_rpm.kind == "rate_limited"
    assert err_rpm.retry_after_s == 28.0

    # 2. Billing disabled / spend cap -> credit_exhausted!
    billing_body = json.dumps({
        "error": {
            "code": 403,
            "status": "PERMISSION_DENIED",
            "message": "This API method requires billing to be enabled.",
            "details": [{"reason": "BILLING_DISABLED"}],
        }
    }).encode("utf-8")
    err_bill = rh.classify_gemini_error(403, billing_body, {}, route_id="gemini_paid")
    assert err_bill.kind == "credit_exhausted"

    # 3. Invalid key -> auth_failed!
    bad_key_body = json.dumps({
        "error": {"code": 400, "message": "API key not valid.", "details": [{"reason": "API_KEY_INVALID"}]}
    }).encode("utf-8")
    assert rh.classify_gemini_error(401, bad_key_body, {}, route_id="gemini_free").kind == "auth_failed"


def test_cooldown_auto_recovers_exponentially_while_credit_exhausted_stays_paused_until_reset(tmp_path):
    now = [1000.0]
    ledger = rh.SpendLedger(tmp_path / "spend.sqlite3")
    tracker = rh.RouteHealthTracker(ledger=ledger, clock=lambda: now[0])
    cfg = routing.default_route_config("gemini_free")

    # First rate limit without Retry-After -> 30s cooldown
    delay1 = tracker.record_error("gemini_free", rh.ProviderError("gemini_free", "rate_limited", "Busy"))
    assert delay1 == 30
    st1 = tracker.effective_status("gemini_free", cfg)
    assert st1["status"] == "cooldown" and st1["cooldownRemainingS"] == 30

    # Auto-recovers after 31s (NEVER marked credit_exhausted!)
    now[0] += 31.0
    assert tracker.effective_status("gemini_free", cfg)["status"] == "ready"

    # Second consecutive rate limit -> 60s exponential backoff
    delay2 = tracker.record_error("gemini_free", rh.ProviderError("gemini_free", "rate_limited", "Busy again"))
    assert delay2 == 60
    tracker.record_success("gemini_free")
    assert tracker.effective_status("gemini_free", cfg)["status"] == "ready"

    # Credit exhaustion stays paused indefinitely until explicit reset_cooldown()
    paid_cfg = routing.default_route_config("openai_paid")
    paid_cfg["paid_opt_in"] = True
    paid_cfg["enabled"] = True
    tracker.record_error("openai_paid", rh.ProviderError("openai_paid", "credit_exhausted", "No credits"))
    now[0] += 9999.0
    assert tracker.effective_status("openai_paid", paid_cfg)["status"] == "credit_exhausted"
    tracker.reset_cooldown("openai_paid")
    assert tracker.effective_status("openai_paid", paid_cfg)["status"] == "ready"


def test_promotional_credit_expiry_and_spending_limit_preflight_guard(tmp_path):
    ledger = rh.SpendLedger(tmp_path / "agent-spend.sqlite3")
    tracker = rh.RouteHealthTracker(ledger=ledger)
    paid_cfg = {
        "enabled": True,
        "paid_opt_in": True,
        "allow_paid_fallback": True,
        "model": "gpt-6.1-terra",
        "promo_credit_usd": 1.00,
        "promo_expiry": "2026-12-31",
        "spending_limit_usd": 0.50,
    }

    # 1. Before expiry: usage draws from promotional credit first (billedSpendUsd remains 0!)
    today_before = date(2026, 12, 15)
    tracker.preflight_budget("openai_paid", paid_cfg, today=today_before)
    # 400k input @ $1.25/M = $0.50 + 30k output @ $10/M = $0.30 -> $0.80 total (all covered by $1.00 promo)
    snap1 = ledger.record_usage("openai_paid", "gpt-6.1-terra", 400_000, 30_000, paid_cfg, today=today_before)
    assert snap1["promoUsedUsd"] == pytest.approx(0.80, abs=1e-4)
    assert snap1["promoRemainingUsd"] == pytest.approx(0.20, abs=1e-4)
    assert snap1["billedSpendUsd"] == pytest.approx(0.0, abs=1e-6)
    assert snap1["calls"] == 1

    # 2. Next call ($0.60) consumes remaining $0.20 promo + $0.40 billed (still under $0.50 cap)
    snap2 = ledger.record_usage("openai_paid", "gpt-6.1-terra", 0, 60_000, paid_cfg, today=today_before)
    assert snap2["promoRemainingUsd"] == pytest.approx(0.0, abs=1e-6)
    assert snap2["billedSpendUsd"] == pytest.approx(0.40, abs=1e-4)

    # 3. Pushing billed spend to $0.50 triggers pre-flight budget_reached BEFORE any network call!
    ledger.record_usage("openai_paid", "gpt-6.1-terra", 0, 10_000, paid_cfg, today=today_before)
    with pytest.raises(rh.ProviderError) as exc_info:
        tracker.preflight_budget("openai_paid", paid_cfg, today=today_before)
    assert exc_info.value.kind == "budget_reached"

    # 4. Expired promotional credit immediately yields $0 remaining even if unused
    assert rh.promo_remaining_usd(50.0, "2026-12-31", 0.0, today=date(2027, 1, 1)) == 0.0

    # 5. Reset spend restores budget eligibility immediately
    tracker.reset_spend("openai_paid")
    tracker.preflight_budget("openai_paid", paid_cfg, today=today_before)
    assert ledger.snapshot("openai_paid", paid_cfg, today=today_before)["calls"] == 0
