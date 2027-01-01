"""Headless unit tests for 5-provider desktop agent routing and billing guards (`utils/agent_routing.py`)."""
from __future__ import annotations

import pytest

from utils import agent_routing as routing

pytestmark = pytest.mark.core_headless


def test_default_routing_disables_paid_routes_and_orders_free_before_paid():
    cfg = routing.default_agent_routing()
    assert cfg["mode"] == "auto"
    assert cfg["pinned_route"] == ""
    assert cfg["route_order"] == [
        "openai_sub",
        "antigravity_sub",
        "gemini_free",
        "gemini_paid",
        "openai_paid",
    ]
    for free_id in ("openai_sub", "antigravity_sub", "gemini_free"):
        assert cfg["routes"][free_id]["enabled"] is True
        assert cfg["routes"][free_id]["paid_opt_in"] is False
    for paid_id in ("gemini_paid", "openai_paid"):
        assert cfg["routes"][paid_id]["enabled"] is False
        assert cfg["routes"][paid_id]["paid_opt_in"] is False
        assert cfg["routes"][paid_id]["allow_paid_fallback"] is False
        assert cfg["routes"][paid_id]["spending_limit_usd"] == 5.0
        assert cfg["routes"][paid_id]["promo_credit_usd"] == 0.0
    assert routing.is_valid_agent_routing_setting(cfg) is True


def test_normalization_enforces_hard_billing_invariant_and_salvages_order():
    tampered = {
        "mode": "auto",
        "route_order": ["gemini_free", "bogus", "openai_sub"],
        "routes": {
            "openai_paid": {
                "enabled": True,          # Must be forced False because paid_opt_in is False!
                "paid_opt_in": False,
                "allow_paid_fallback": True,  # Must be forced False!
                "model": "gpt-6.3-astra",
                "promo_credit_usd": 25.0,
                "promo_expiry": "2027-06-30",
                "spending_limit_usd": 12.5,
            },
            "gemini_paid": {
                "enabled": True,
                "paid_opt_in": True,
                "allow_paid_fallback": True,
                "model": "gemini-4-carbon",
                "promo_expiry": "not-a-date",
            },
        },
    }
    norm = routing.normalize_agent_routing(tampered)
    assert norm["route_order"] == [
        "gemini_free", "openai_sub", "antigravity_sub", "gemini_paid", "openai_paid",
    ]
    assert norm["routes"]["openai_paid"]["enabled"] is False
    assert norm["routes"]["openai_paid"]["allow_paid_fallback"] is False
    assert norm["routes"]["openai_paid"]["model"] == "gpt-6.3-astra"
    assert norm["routes"]["openai_paid"]["promo_credit_usd"] == 25.0
    assert norm["routes"]["openai_paid"]["promo_expiry"] == "2027-06-30"
    assert norm["routes"]["gemini_paid"]["enabled"] is True
    assert norm["routes"]["gemini_paid"]["paid_opt_in"] is True
    assert norm["routes"]["gemini_paid"]["allow_paid_fallback"] is True
    assert norm["routes"]["gemini_paid"]["promo_expiry"] == ""
    assert routing.is_valid_agent_routing_setting(norm) is True


def test_reorder_routes_and_ranked_selection_with_paid_fallback_gating():
    cfg = routing.default_agent_routing()
    moved = routing.move_route_in_order(cfg, "gemini_free", "up")
    assert moved["route_order"][:3] == ["openai_sub", "gemini_free", "antigravity_sub"]
    # Moving first item up is a clean no-op
    same = routing.move_route_in_order(moved, "openai_sub", "up")
    assert same["route_order"] == moved["route_order"]

    # Paid route opted-in for primary use, but allow_paid_fallback=False
    cfg["routes"]["openai_paid"]["paid_opt_in"] = True
    cfg["routes"]["openai_paid"]["enabled"] = True
    cfg["routes"]["openai_paid"]["allow_paid_fallback"] = False

    avail = {
        "openai_sub": True,
        "antigravity_sub": False,
        "gemini_free": False,
        "gemini_paid": True,   # NOT opted in!
        "openai_paid": True,
    }
    health_ready = {rid: "ready" for rid in routing.ROUTE_IDS}
    assert routing.select_initial_route(cfg, avail, health_ready) == "openai_sub"

    # When openai_sub enters cooldown, openai_paid MUST NOT be used unless allow_paid_fallback=True!
    health_cool = dict(health_ready, openai_sub="cooldown")
    assert routing.select_initial_route(cfg, avail, health_cool) == ""
    assert routing.next_failover_route(cfg, "openai_sub", avail, health_cool) == ""

    # Opting into paid fallback explicitly allows automatic failover to openai_paid
    cfg["routes"]["openai_paid"]["allow_paid_fallback"] = True
    assert routing.select_initial_route(cfg, avail, health_cool) == "openai_paid"
    assert routing.next_failover_route(cfg, "openai_sub", avail, health_cool) == "openai_paid"
    # Un-opted gemini_paid is STILL never eligible even when credential exists
    assert "gemini_paid" not in routing.eligible_routes(cfg, avail, health_ready, is_failover=True)


def test_pinned_mode_never_fails_over_and_vision_filter_skips_antigravity():
    cfg = routing.default_agent_routing()
    cfg["mode"] = "pinned"
    cfg["pinned_route"] = "antigravity_sub"
    avail = {rid: True for rid in routing.ROUTE_IDS}
    health = {rid: "ready" for rid in routing.ROUTE_IDS}

    assert routing.select_initial_route(cfg, avail, health) == "antigravity_sub"
    assert routing.next_failover_route(cfg, "antigravity_sub", avail, health) == ""
    assert routing.select_initial_route(cfg, avail, health, require_vision=True) == ""

    cfg["mode"] = "auto"
    cfg["pinned_route"] = ""
    avail["openai_sub"] = False
    assert routing.select_initial_route(cfg, avail, health, require_vision=False) == "antigravity_sub"
    assert routing.select_initial_route(cfg, avail, health, require_vision=True) == "gemini_free"


def test_openai_sub_excludes_unsupported_gpt54_models_while_openai_paid_keeps_them():
    codex_models = routing.supported_model_ids("openai_sub")
    paid_models = routing.supported_model_ids("openai_paid")
    assert codex_models == ("gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra")
    assert "gpt-5.4" not in codex_models and "gpt-5.4-mini" not in codex_models
    assert "gpt-5.4" in paid_models and "gpt-5.4-mini" in paid_models

    # Legacy settings saved with gpt-5.4 on openai_sub normalize cleanly back to default
    stale = routing.default_agent_routing()
    stale["routes"]["openai_sub"]["model"] = "gpt-5.4"
    assert routing.is_valid_agent_routing_setting(stale) is False
    migrated = routing.normalize_agent_routing(stale)
    assert migrated["routes"]["openai_sub"]["model"] == "gpt-6.1-terra"
    assert routing.is_valid_agent_routing_setting(migrated) is True


def test_v0162_gemini_catalog_excludes_deprecated_25_models_and_capability_aware_vision_routing():
    # 1. Deprecated 404 Gemini 2.5 models removed; live 3.5/3.8 models present with 3.5-flash-lite default
    free_models = routing.supported_model_ids("gemini_free")
    paid_models = routing.supported_model_ids("gemini_paid")
    assert free_models[0] == "gemini-3.5-flash-lite"
    assert "gemini-2.5-flash" not in free_models and "gemini-2.5-flash-lite" not in free_models
    assert "gemini-2.5-flash" not in paid_models and "gemini-2.5-pro" not in paid_models
    assert "gemini-3.5-flash" in free_models and "gemini-3.8-flash" in free_models

    stale = routing.default_agent_routing()
    stale["routes"]["gemini_free"]["model"] = "gemini-2.5-flash"
    assert routing.normalize_agent_routing(stale)["routes"]["gemini_free"]["model"] == "gemini-3.5-flash-lite"

    # 2. task_prefers_vision detects visual prompts & UIA-sparse browser/canvas surfaces
    assert routing.task_prefers_vision("Highlight the red play button on monitor 2") == (True, "visual_prompt")
    assert routing.task_prefers_vision("Circle the chart and pin a note") == (True, "visual_prompt")
    assert routing.task_prefers_vision("Click mute", controls_count=2, app="Chrome") == (True, "uia_sparse")
    assert routing.task_prefers_vision("Open Notepad and type hello", controls_count=12, app="Notepad") == (False, "")

    # 3. select_preferred_route prefers vision in Auto without EVER bypassing Paid Opt-In or Pinned mode
    cfg = routing.default_agent_routing()
    cfg["route_order"] = ["antigravity_sub", "gemini_free", "openai_sub", "gemini_paid", "openai_paid"]
    avail = {
        "antigravity_sub": True,
        "gemini_free": True,
        "openai_sub": False,
        "gemini_paid": True,   # NOT opted in
        "openai_paid": True,   # NOT opted in
    }
    health = {rid: "ready" for rid in routing.ROUTE_IDS}

    # Non-visual task follows ranked order (antigravity_sub first)
    assert routing.select_preferred_route(cfg, avail, health, prefer_vision=False) == ("antigravity_sub", "")
    # Visual task promotes gemini_free ahead of antigravity_sub
    assert routing.select_preferred_route(cfg, avail, health, prefer_vision=True) == ("gemini_free", "")

    # When no free/sub vision route is available, NEVER bypasses un-opted paid routes; falls back with calm visionNotice
    avail["gemini_free"] = False
    rid, notice = routing.select_preferred_route(cfg, avail, health, prefer_vision=True)
    assert rid == "antigravity_sub"
    assert "Antigravity" in notice and "screen vision" in notice

    # Pinned mode strictly honors user pin even when vision route is available
    avail["gemini_free"] = True
    cfg["mode"] = "pinned"
    cfg["pinned_route"] = "antigravity_sub"
    rid_pin, pin_notice = routing.select_preferred_route(cfg, avail, health, prefer_vision=True)
    assert rid_pin == "antigravity_sub" and "Pinned to Antigravity" in pin_notice


def test_text_only_gemini_never_promotes_unapproved_paid_vision():
    cfg = routing.default_agent_routing()
    cfg["route_order"] = ["gemini_free", "antigravity_sub", "openai_sub", "gemini_paid", "openai_paid"]
    cfg["routes"]["openai_paid"].update(enabled=True, paid_opt_in=True, allow_paid_fallback=False)
    avail = {"gemini_free": True, "openai_paid": True}
    def preferred():
        return routing.select_preferred_route(cfg, avail, {}, prefer_vision=True, gemini_images=False)

    rid, notice = preferred()
    assert rid == "gemini_free" and "text" in notice
    avail["openai_sub"] = True
    assert preferred() == ("openai_sub", "")
    cfg.update(mode="pinned", pinned_route="gemini_free")
    assert preferred()[0] == "gemini_free"
