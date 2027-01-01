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


def test_codex_human_readable_reset_date_and_unsupported_model_classification(tmp_path):
    from datetime import timezone as _tz

    # 1. Human-readable Codex usage-limit date parses to UTC ISO and drives cooldown auto-recovery
    live_msg = (
        "You’ve hit your usage limit. Visit https://chatgpt.com/settings/usage "
        "to purchase more credits or try again at Jan 6th, 2027 3:48 AM."
    )
    iso_utc = rh._parse_human_reset_iso(live_msg, local_tz=_tz.utc)
    assert iso_utc == "2027-01-06T03:48:00Z"

    err = rh.classify_codex_error(1, live_msg)
    assert err.kind == "quota_exhausted"
    assert err.reset_iso.endswith("Z") and err.reset_iso.startswith("2027-01-0")

    now = [5000.0]
    tracker = rh.RouteHealthTracker(ledger=rh.SpendLedger(tmp_path / "codex-reset.sqlite3"), clock=lambda: now[0])
    cfg = routing.default_route_config("openai_sub")
    cooldown_s = tracker.record_error("openai_sub", err)
    assert cooldown_s > 0
    st = tracker.effective_status("openai_sub", cfg)
    assert st["status"] == "quota_exhausted" and st["quotaResetIso"] == err.reset_iso and st["cooldownRemainingS"] > 0
    # Once clock advances past reset time, route auto-recovers back to ready!
    now[0] += cooldown_s + 2.0
    assert tracker.effective_status("openai_sub", cfg)["status"] == "ready"

    # 2. Unsupported Codex model error gets a clean actionable message with failover allowed
    unsup = rh.classify_codex_error(
        1,
        "The 'gpt-5.4' model is not supported when using Codex with a ChatGPT account.",
    )
    assert unsup.kind == "unavailable"
    assert unsup.failover_allowed is True
    assert "not supported" in unsup.safe_message.casefold()
    assert "GPT-6.1 Terra" in unsup.safe_message


def test_status_display_label_distinguishes_key_needed_cli_not_installed_and_checking():
    assert rh.status_display_label(
        "ready", enabled=False, paid=True, paid_opt_in=False, has_credential=False, auth_kind="api_key"
    ) == "Opt-in required"
    assert rh.status_display_label(
        "ready", enabled=False, paid=False, paid_opt_in=False, has_credential=True, auth_kind="api_key"
    ) == "Disabled"
    # Gemini Free without a saved key MUST say "Key needed", NEVER "Not signed in"!
    assert rh.status_display_label(
        "ready", enabled=True, paid=False, paid_opt_in=False, has_credential=False, auth_kind="api_key"
    ) == "Key needed"
    assert rh.status_display_label(
        "ready", enabled=True, paid=True, paid_opt_in=True, has_credential=False, auth_kind="api_key"
    ) == "Key needed"
    # CLI routes distinguish Checking..., CLI not installed, and Not signed in
    assert rh.status_display_label(
        "ready", enabled=True, paid=False, paid_opt_in=False, has_credential=False,
        auth_kind="cli_codex", probing=True, cli_installed=False,
    ) == "Checking..."
    assert rh.status_display_label(
        "ready", enabled=True, paid=False, paid_opt_in=False, has_credential=False,
        auth_kind="cli_codex", probing=False, cli_installed=False,
    ) == "CLI not installed"
    assert rh.status_display_label(
        "ready", enabled=True, paid=False, paid_opt_in=False, has_credential=False,
        auth_kind="cli_agy", probing=False, cli_installed=True,
    ) == "Not signed in"


def test_v0163_route_telemetry_ewma_latency_and_rolling_success_rate(tmp_path):
    from utils import agent_routing as ar

    tracker = rh.RouteHealthTracker(ledger=rh.SpendLedger(tmp_path / "telemetry.sqlite3"))
    cfg = ar.default_route_config("gemini_free")

    # Initial state: no samples -> 0 ms latency, -1% success rate
    s0 = tracker.effective_status("gemini_free", cfg, has_credential=True)
    assert s0["avgLatencyMs"] == 0
    assert s0["lastLatencyMs"] == 0
    assert s0["successRatePct"] == -1
    assert s0["recentSuccesses"] == 0 and s0["recentFailures"] == 0

    # First latency seeds EWMA directly; second blends alpha=0.35
    tracker.record_success("gemini_free", latency_ms=2000)
    s1 = tracker.effective_status("gemini_free", cfg, has_credential=True)
    assert s1["avgLatencyMs"] == 2000 and s1["lastLatencyMs"] == 2000
    assert s1["successRatePct"] == 100 and s1["recentSuccesses"] == 1 and s1["recentFailures"] == 0

    tracker.record_success("gemini_free", latency_ms=1000)
    s2 = tracker.effective_status("gemini_free", cfg, has_credential=True)
    # 0.35 * 1000 + 0.65 * 2000 = 1650
    assert s2["avgLatencyMs"] == 1650 and s2["lastLatencyMs"] == 1000
    assert s2["successRatePct"] == 100 and s2["recentSuccesses"] == 2

    # Error counts toward rolling failure window without zeroing EWMA latency
    tracker.record_error("gemini_free", rh.ProviderError("gemini_free", "rate_limited", "429"))
    s3 = tracker.effective_status("gemini_free", cfg, has_credential=True)
    assert s3["recentSuccesses"] == 2 and s3["recentFailures"] == 1
    assert s3["successRatePct"] == 67
    assert s3["avgLatencyMs"] == 1650

    # Rolling window caps at 20 outcomes (older failures drop out)
    for _ in range(20):
        tracker.record_success("gemini_free")  # 1-arg call remains backwards-compatible
    s4 = tracker.effective_status("gemini_free", cfg, has_credential=True)
    assert s4["recentSuccesses"] == 20 and s4["recentFailures"] == 0 and s4["successRatePct"] == 100


def test_v0163_spend_ledger_80pct_budget_warning_and_7day_promo_expiry_alerts(tmp_path):
    ledger = rh.SpendLedger(tmp_path / "alerts.sqlite3")
    today = date(2026, 6, 10)

    # 1. Active promo credit expiring in 5 days -> promoExpiringSoon=True, budgetWarning=False
    cfg_promo_soon = {
        "promo_credit_usd": 5.0,
        "promo_expiry": "2026-06-15",
        "spending_limit_usd": 10.0,
        "paid_opt_in": True,
    }
    snap_soon = ledger.snapshot("gemini_paid", cfg_promo_soon, today=today)
    assert snap_soon["promoDaysLeft"] == 5
    assert snap_soon["promoExpiringSoon"] is True
    assert snap_soon["budgetWarning"] is False
    assert snap_soon["budgetUsagePct"] == 0

    # 2. Promo expiring in 8 days -> NOT expiring soon yet (days_left == 8)
    snap_later = ledger.snapshot("gemini_paid", {**cfg_promo_soon, "promo_expiry": "2026-06-18"}, today=today)
    assert snap_later["promoDaysLeft"] == 8 and snap_later["promoExpiringSoon"] is False

    # 3. Promo expiring today (0 days left) -> promoExpiringSoon=True; past expiry -> -1 & False
    snap_today = ledger.snapshot("gemini_paid", {**cfg_promo_soon, "promo_expiry": "2026-06-10"}, today=today)
    assert snap_today["promoDaysLeft"] == 0 and snap_today["promoExpiringSoon"] is True
    snap_expired = ledger.snapshot("gemini_paid", {**cfg_promo_soon, "promo_expiry": "2026-06-09"}, today=today)
    assert snap_expired["promoDaysLeft"] == -1 and snap_expired["promoExpiringSoon"] is False

    # 4. Paid route with zero promo remaining at ~88% of $0.50 spend limit -> budgetWarning=True
    cfg_paid = {
        "promo_credit_usd": 0.0,
        "promo_expiry": "",
        "spending_limit_usd": 0.5,
        "paid_opt_in": True,
    }
    # 1M input + 22,222 output on gpt-5.4-mini ~= $0.44 -> 88% of $0.50
    ledger.record_usage("openai_paid", "gpt-5.4-mini", 1_000_000, 22_222, cfg_paid, today=today)
    snap_warn = ledger.snapshot("openai_paid", cfg_paid, today=today)
    assert 80 <= snap_warn["budgetUsagePct"] < 100
    assert snap_warn["budgetWarning"] is True

    # 5. Once >= 100% spend limit reached, budgetWarning flips False (handled by budget_reached)
    ledger.record_usage("openai_paid", "gpt-5.4-mini", 500_000, 0, cfg_paid, today=today)
    snap_full = ledger.snapshot("openai_paid", cfg_paid, today=today)
    assert snap_full["budgetUsagePct"] >= 100
    assert snap_full["budgetWarning"] is False

    # 6. Free route never triggers budgetWarning or promoExpiringSoon
    snap_free = ledger.snapshot("gemini_free", cfg_promo_soon, today=today)
    assert snap_free["budgetUsagePct"] == 0 and snap_free["budgetWarning"] is False


@pytest.mark.parametrize("fault", ["corrupt", "locked", "bad_total", "bad_path", "write_blocked"])
def test_unavailable_spend_store_never_authorizes_a_paid_request(tmp_path, fault):
    import sqlite3
    from contextlib import closing
    path = tmp_path / "ledger.db"
    ledger = rh.SpendLedger(path)
    tracker = rh.RouteHealthTracker(ledger=ledger)
    rid, model = "gemini_paid", "gemini-helium"
    cfg = dict(routing.default_route_config(rid), enabled=True, paid_opt_in=True, promo_credit_usd=100)
    ledger.record_usage(rid, model, 90, 120, cfg)
    if fault == "corrupt":
        path.write_bytes(b"not a sqlite database")
    if fault == "bad_path":
        ledger = rh.SpendLedger(path / "impossible.db")
        tracker = rh.RouteHealthTracker(ledger=ledger)
    with closing(sqlite3.connect(path)) as db:
        if fault == "locked":
            db.execute("BEGIN EXCLUSIVE")
        elif fault == "bad_total":
            db.execute("UPDATE route_spend SET billed_used_usd='broken'")
            db.commit()
        elif fault == "write_blocked":
            db.execute("CREATE TRIGGER block BEFORE INSERT ON route_pending BEGIN SELECT RAISE(ABORT, 'blocked'); END")
        if fault != "write_blocked":
            assert ledger.snapshot(rid, cfg)["ledgerAvailable"] is False
            assert tracker.effective_status(rid, cfg)["status"] == "ledger_unavailable"
            with pytest.raises(rh.ProviderError, match="Spend tracking"):
                tracker.preflight_budget(rid, cfg)
        with pytest.raises(rh.ProviderError, match="Spend tracking"):
            ledger.paid_request(rid, model, cfg, lambda: pytest.fail("must not send"), lambda r: r)
        if fault in ("locked", "bad_path", "corrupt"):
            with pytest.raises(rh.ProviderError):
                tracker.reset_spend(rid)
        assert ledger.check_budget("openai_sub", {})[0]  # unrelated subscription unaffected
    if fault == "locked":
        assert tracker.effective_status(rid, cfg)["status"] == "ready"
        assert ledger.snapshot(rid, cfg)["calls"] == 1


@pytest.mark.parametrize("fault", ["failed_write", "missing_usage", "interrupted", "parallel", "rejected"])
def test_paid_spend_ticket_survives_crash_and_settles_once(tmp_path, monkeypatch, fault):
    import sqlite3
    path = tmp_path / "spend.db"
    ledger = rh.SpendLedger(path)
    rid, model = "openai_paid", "gpt-6.1-terra"
    cfg = dict(routing.default_route_config(rid), enabled=True, paid_opt_in=True)
    sent = []
    def send():
        sent.append(1)
        if fault == "failed_write":
            def fail(*args):
                raise sqlite3.OperationalError("disk full")
            monkeypatch.setattr(ledger, "_book", fail)
        if fault == "interrupted":
            raise OSError("lost response")
        if fault == "missing_usage":
            return {}
        if fault == "rejected":
            raise rh.ProviderError(rid, "rate_limited", "Busy")
        with pytest.raises(rh.ProviderError):
            ledger.reset_spend(rid)
        with pytest.raises(rh.ProviderError):
            rh.SpendLedger(path).paid_request(rid, model, cfg, send, lambda x: x)
        return dict(input_tokens=4000, output_tokens=500)
    if fault == "parallel":
        ledger.paid_request(rid, model, cfg, send, lambda x: x)
    else:
        with pytest.raises((rh.ProviderError, OSError)):
            ledger.paid_request(rid, model, cfg, send, lambda x: x)
    assert sent == [1]
    reopened = rh.SpendLedger(path)
    ok, state = reopened.check_budget(rid, cfg)
    assert ok == (fault in ("parallel", "rejected"))
    assert state["pendingSpend"] == (not ok)
    if not ok:
        with pytest.raises(rh.ProviderError):
            reopened.paid_request(rid, model, cfg, lambda: pytest.fail("sent twice"), lambda x: x)
        reopened.reset_spend(rid)
        assert reopened.check_budget(rid, cfg)[0]
    assert state["calls"] == (1 if fault == "parallel" else 0)
    assert state["billedSpendUsd"] == (0.01 if fault == "parallel" else 0.0)
