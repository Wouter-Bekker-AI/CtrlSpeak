"""Desktop Agent 5-provider routing schema, billing guards, and eligibility resolution.

Supports 5 independent selectable providers with ranked automatic failover and
strict paid-API billing protection (paid routes disabled by default, requiring
explicit opt-in for primary use and separate opt-in for automatic failover).
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date
import math
import re
from typing import Any, Mapping, Sequence


ROUTE_IDS: tuple[str, ...] = (
    "openai_sub",
    "antigravity_sub",
    "gemini_free",
    "gemini_paid",
    "openai_paid",
)
PAID_ROUTE_IDS = frozenset({"gemini_paid", "openai_paid"})
SUBSCRIPTION_ROUTE_IDS = frozenset({"openai_sub", "antigravity_sub"})
API_KEY_ROUTE_IDS = frozenset({"gemini_free", "gemini_paid", "openai_paid"})
GEMINI_ROUTES = frozenset({"gemini_free", "gemini_paid"})
VISION_ROUTE_IDS = frozenset({"openai_sub", "gemini_free", "gemini_paid", "openai_paid"})
SUPPORTED_ROUTING_MODES = ("auto", "pinned")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ROUTE_META: dict[str, dict[str, Any]] = {
    "openai_sub": {
        "id": "openai_sub",
        "label": "OpenAI Subscription (Codex)",
        "shortLabel": "Codex",
        "tier": "subscription",
        "tierBadge": "SUBSCRIPTION",
        "authKind": "cli_codex",
        "paid": False,
        "vision": True,
        "fullDesktop": True,
        "autonomous": True,
        "capabilities": "Full dual-monitor vision · batching · annotations",
        "defaultEnabled": True,
        "models": (
            ("gpt-6.1-terra", "GPT-6.1 Terra"),
            ("gpt-6.2-sol", "GPT-6.2 Sol"),
            ("gpt-6.3-astra", "GPT-6.3 Astra"),
        ),
    },
    "antigravity_sub": {
        "id": "antigravity_sub",
        "label": "Antigravity Subscription (CLI)",
        "shortLabel": "Antigravity",
        "tier": "subscription",
        "tierBadge": "SUBSCRIPTION",
        "authKind": "cli_agy",
        "paid": False,
        "vision": False,
        "fullDesktop": False,
        "autonomous": False,
        "capabilities": "Controls + local OCR · no shell or file tools",
        "defaultEnabled": True,
        "models": (
            ("gemini-helium-high", "Gemini Helium High"),
            ("gemini-helium-medium", "Gemini Helium Medium"),
            ("gemini-helium-low", "Gemini Helium Low"),
            ("gemini-helium-xhigh", "Gemini Helium XHigh"),
            ("gemini-4-neon-low", "Gemini 4 Neon Low"),
            ("gemini-4-neon-medium", "Gemini 4 Neon Medium"),
            ("gemini-4-neon-high", "Gemini 4 Neon High"),
            ("gemini-4-carbon-low", "Gemini 4 Carbon Low"),
            ("gemini-4-carbon-medium", "Gemini 4 Carbon Medium"),
            ("gemini-4-hydrogen-low", "Gemini 4 Hydrogen Low"),
        ),
    },
    "gemini_free": {
        "id": "gemini_free",
        "label": "Gemini Free API",
        "shortLabel": "Gemini Free",
        "tier": "free_api",
        "tierBadge": "FREE ROUTE",
        "authKind": "api_key",
        "paid": False,
        "vision": True,
        "fullDesktop": True,
        "autonomous": True,
        "capabilities": "Session screen sharing · Check the project tier in AI Studio",
        "defaultEnabled": True,
        "models": (
            ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
            ("gemini-3.5-flash", "Gemini 3.5 Flash"),
            ("gemini-3.8-flash", "Gemini 3.8 Flash"),
            ("gemini-4-neon", "Gemini 4 Neon"),
        ),
    },
    "gemini_paid": {
        "id": "gemini_paid",
        "label": "Gemini Paid API",
        "shortLabel": "Gemini Paid",
        "tier": "paid_api",
        "tierBadge": "PAID · OPT-IN",
        "authKind": "api_key",
        "paid": True,
        "vision": True,
        "fullDesktop": True,
        "autonomous": True,
        "capabilities": "Session screen sharing · separate paid key · local spend limits",
        "defaultEnabled": False,
        "models": (
            ("gemini-helium", "Gemini Helium"),
            ("gemini-4-neon", "Gemini 4 Neon"),
            ("gemini-4-carbon", "Gemini 4 Carbon"),
            ("gemini-3.8-flash", "Gemini 3.8 Flash"),
            ("gemini-3.5-flash", "Gemini 3.5 Flash"),
            ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
        ),
    },
    "openai_paid": {
        "id": "openai_paid",
        "label": "OpenAI Paid API",
        "shortLabel": "OpenAI Paid",
        "tier": "paid_api",
        "tierBadge": "PAID · OPT-IN",
        "authKind": "api_key",
        "paid": True,
        "vision": True,
        "fullDesktop": True,
        "autonomous": True,
        "capabilities": "Full dual-monitor vision · separate from Dictation · spend-capped",
        "defaultEnabled": False,
        "models": (
            ("gpt-6.1-terra", "GPT-6.1 Terra"),
            ("gpt-6.2-sol", "GPT-6.2 Sol"),
            ("gpt-6.3-astra", "GPT-6.3 Astra"),
            ("gpt-5.4", "GPT-5.4"),
            ("gpt-5.4-mini", "GPT-5.4 Mini"),
        ),
    },
}

# Estimated USD per 1M tokens (input, output) for local client-side spend metering.
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "gpt-6.1-terra": (1.25, 10.0),
    "gpt-6.2-sol": (2.50, 15.0),
    "gpt-6.3-astra": (5.00, 20.0),
    "gpt-5.4": (2.50, 10.0),
    "gpt-5.4-mini": (0.40, 1.60),
    "gemini-helium": (1.25, 10.0),
    "gemini-4-neon": (0.50, 3.00),
    "gemini-4-carbon": (2.50, 15.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.8-flash": (0.30, 2.50),
}

_LEGACY_TO_ROUTE = {
    "openai": "openai_paid",
    "helium": "antigravity_sub",
    "gemini": "gemini_free",
}
_ROUTE_TO_LEGACY = {
    "openai_sub": "openai",
    "openai_paid": "openai",
    "antigravity_sub": "helium",
    "gemini_free": "gemini",
    "gemini_paid": "gemini",
}


def route_models(route_id: str) -> tuple[tuple[str, str], ...]:
    meta = ROUTE_META.get(route_id)
    return meta["models"] if meta else ()


def supported_model_ids(route_id: str) -> tuple[str, ...]:
    return tuple(mid for mid, _label in route_models(route_id))


def default_model_for(route_id: str) -> str:
    models = route_models(route_id)
    return models[0][0] if models else ""


def model_label(route_id: str, model_id: str) -> str:
    for mid, label in route_models(route_id):
        if mid == model_id:
            return label
    return str(model_id or "")


def route_label(route_id: str, *, short: bool = False) -> str:
    meta = ROUTE_META.get(route_id)
    if not meta:
        return str(route_id or "")
    return str(meta["shortLabel"] if short else meta["label"])


def is_paid_route(route_id: str) -> bool:
    return route_id in PAID_ROUTE_IDS


def route_supports_vision(route_id: str) -> bool:
    return route_id in VISION_ROUTE_IDS


def canonical_route_id(value: str | None) -> str:
    cleaned = str(value or "").strip().lower()
    if cleaned in ROUTE_META:
        return cleaned
    return _LEGACY_TO_ROUTE.get(cleaned, "")


def legacy_provider_for_route(route_id: str) -> str:
    return _ROUTE_TO_LEGACY.get(route_id, "")


def valid_expiry_date(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if not _DATE_RE.fullmatch(text):
        raise ValueError("Use YYYY-MM-DD for promotional credit expiry, or leave blank.")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError("Enter a real calendar date in YYYY-MM-DD format.") from exc
    return text


def _bounded_usd(value: object, default: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num) or num < 0.0:
        return default
    return round(min(10_000.0, num), 2)


def default_route_config(route_id: str) -> dict[str, Any]:
    meta = ROUTE_META[route_id]
    paid = bool(meta["paid"])
    return {
        "enabled": bool(meta["defaultEnabled"]),
        "model": default_model_for(route_id),
        "paid_opt_in": False,
        "allow_paid_fallback": False,
        "promo_credit_usd": 0.0,
        "promo_expiry": "",
        "spending_limit_usd": 5.0 if paid else 0.0,
    }


def default_agent_routing() -> dict[str, Any]:
    return {
        "mode": "auto",
        "pinned_route": "",
        "route_order": list(ROUTE_IDS),
        "routes": {rid: default_route_config(rid) for rid in ROUTE_IDS},
    }


def normalize_agent_routing(raw: object) -> dict[str, Any]:
    """Return a clean, billing-safe agent_routing config dict from any raw input."""
    base = default_agent_routing()
    if not isinstance(raw, Mapping):
        return base

    mode = str(raw.get("mode") or "auto").strip().lower()
    if mode not in SUPPORTED_ROUTING_MODES:
        mode = "auto"
    base["mode"] = mode

    pinned = str(raw.get("pinned_route") or "").strip().lower()
    if pinned not in ROUTE_META:
        pinned = ""
    base["pinned_route"] = pinned

    order_raw = raw.get("route_order")
    order: list[str] = []
    if isinstance(order_raw, (list, tuple)):
        for item in order_raw:
            rid = str(item or "").strip().lower()
            if rid in ROUTE_META and rid not in order:
                order.append(rid)
    for rid in ROUTE_IDS:
        if rid not in order:
            order.append(rid)
    base["route_order"] = order

    routes_raw = raw.get("routes")
    if isinstance(routes_raw, Mapping):
        for rid in ROUTE_IDS:
            entry = routes_raw.get(rid)
            if not isinstance(entry, Mapping):
                continue
            cfg = base["routes"][rid]
            paid = is_paid_route(rid)
            valid_models = supported_model_ids(rid)
            model = str(entry.get("model") or "").strip()
            if model in valid_models:
                cfg["model"] = model
            if paid:
                opt_in = entry.get("paid_opt_in") is True
                cfg["paid_opt_in"] = opt_in
                # Hard billing invariant: a paid route cannot be enabled or
                # eligible for fallback unless paid_opt_in is explicitly True.
                cfg["enabled"] = bool(opt_in and entry.get("enabled") is True)
                cfg["allow_paid_fallback"] = bool(opt_in and entry.get("allow_paid_fallback") is True)
                cfg["promo_credit_usd"] = _bounded_usd(entry.get("promo_credit_usd"), 0.0)
                try:
                    cfg["promo_expiry"] = valid_expiry_date(entry.get("promo_expiry"))
                except ValueError:
                    cfg["promo_expiry"] = ""
                cfg["spending_limit_usd"] = _bounded_usd(entry.get("spending_limit_usd"), 5.0)
            else:
                if isinstance(entry.get("enabled"), bool):
                    cfg["enabled"] = entry["enabled"]
                cfg["paid_opt_in"] = False
                cfg["allow_paid_fallback"] = False
                cfg["promo_credit_usd"] = 0.0
                cfg["promo_expiry"] = ""
                cfg["spending_limit_usd"] = 0.0

    if base["mode"] == "pinned" and not base["pinned_route"]:
        base["mode"] = "auto"
    return base


def is_valid_agent_routing_setting(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    mode = value.get("mode")
    if mode not in SUPPORTED_ROUTING_MODES:
        return False
    pinned = value.get("pinned_route", "")
    if pinned not in ("", *ROUTE_IDS):
        return False
    order = value.get("route_order")
    if not isinstance(order, list) or len(order) != len(ROUTE_IDS) or set(order) != set(ROUTE_IDS):
        return False
    routes = value.get("routes")
    if not isinstance(routes, Mapping):
        return False
    for rid in ROUTE_IDS:
        entry = routes.get(rid)
        if not isinstance(entry, Mapping):
            return False
        if not isinstance(entry.get("enabled"), bool):
            return False
        if entry.get("model") not in supported_model_ids(rid):
            return False
        if not isinstance(entry.get("paid_opt_in"), bool):
            return False
        if not isinstance(entry.get("allow_paid_fallback"), bool):
            return False
        if is_paid_route(rid) and not entry["paid_opt_in"] and (entry["enabled"] or entry["allow_paid_fallback"]):
            return False
        try:
            valid_expiry_date(entry.get("promo_expiry", ""))
        except ValueError:
            return False
        for key in ("promo_credit_usd", "spending_limit_usd"):
            raw_num = entry.get(key, 0.0)
            if isinstance(raw_num, bool) or not isinstance(raw_num, (int, float)):
                return False
            if not math.isfinite(float(raw_num)) or float(raw_num) < 0.0 or float(raw_num) > 10_000.0:
                return False
    return True


def move_route_in_order(config: Mapping[str, Any], route_id: str, direction: str) -> dict[str, Any]:
    """Return updated normalized config with route_id moved up (-1) or down (+1)."""
    updated = normalize_agent_routing(config)
    if route_id not in ROUTE_META:
        raise ValueError("Unknown desktop agent route.")
    order = list(updated["route_order"])
    idx = order.index(route_id)
    delta = -1 if str(direction).strip().lower() in ("up", "-1") else 1 if str(direction).strip().lower() in ("down", "1") else 0
    if delta == 0:
        raise ValueError("Choose up or down to reorder routes.")
    new_idx = idx + delta
    if 0 <= new_idx < len(order):
        order[idx], order[new_idx] = order[new_idx], order[idx]
        updated["route_order"] = order
    return updated


_BLOCKING_HEALTH = frozenset({
    "cooldown",
    "credit_exhausted",
    "quota_exhausted",
    "budget_reached",
    "ledger_unavailable",
    "tier_unconfirmed",
    "auth_failed",
    "unavailable",
})


def is_route_eligible(
    route_id: str,
    config: Mapping[str, Any],
    *,
    has_credential: bool,
    health_status: str = "ready",
    is_failover: bool = False,
    require_vision: bool = False,
) -> tuple[bool, str]:
    """Check whether a single route may be selected now; return (eligible, reason)."""
    if route_id not in ROUTE_META:
        return False, "unknown"
    cfg = (config.get("routes") or {}).get(route_id) or default_route_config(route_id)
    if require_vision and not route_supports_vision(route_id):
        return False, "no_vision"
    if is_paid_route(route_id):
        if not cfg.get("paid_opt_in"):
            return False, "paid_opt_in_required"
        if is_failover and not cfg.get("allow_paid_fallback"):
            return False, "paid_fallback_disabled"
    if not cfg.get("enabled"):
        return False, "disabled"
    if not has_credential:
        return False, "not_configured"
    if health_status in _BLOCKING_HEALTH:
        return False, health_status
    return True, "ready"


def eligible_routes(
    config: Mapping[str, Any],
    availability: Mapping[str, bool],
    health: Mapping[str, str],
    *,
    is_failover: bool = False,
    exclude: Sequence[str] = (),
    require_vision: bool = False,
) -> list[str]:
    """Return ordered eligible route IDs under current mode, policy, creds, and health."""
    norm = normalize_agent_routing(config)
    excluded = set(exclude)
    if norm["mode"] == "pinned":
        if is_failover:
            return []
        pinned = norm["pinned_route"]
        if not pinned or pinned in excluded:
            return []
        ok, _ = is_route_eligible(
            pinned,
            norm,
            has_credential=bool(availability.get(pinned)),
            health_status=str(health.get(pinned) or "ready"),
            is_failover=False,
            require_vision=require_vision,
        )
        return [pinned] if ok else []

    out: list[str] = []
    prior_blocked = bool(is_failover)
    for rid in norm["route_order"]:
        if rid in excluded:
            prior_blocked = True
            continue
        cfg = norm["routes"][rid]
        has_cred = bool(availability.get(rid))
        status = str(health.get(rid) or "ready")
        ok, reason = is_route_eligible(
            rid,
            norm,
            has_credential=has_cred,
            health_status=status,
            is_failover=prior_blocked,
            require_vision=require_vision,
        )
        if ok:
            out.append(rid)
        elif cfg.get("enabled") and has_cred and reason in _BLOCKING_HEALTH:
            # An earlier enabled & configured route was skipped due to cooldown/exhaustion;
            # downstream paid routes therefore count as automatic failover and require opt-in.
            prior_blocked = True
    return out


def select_initial_route(
    config: Mapping[str, Any],
    availability: Mapping[str, bool],
    health: Mapping[str, str],
    *,
    require_vision: bool = False,
) -> str:
    candidates = eligible_routes(
        config, availability, health, is_failover=False, require_vision=require_vision
    )
    return candidates[0] if candidates else ""


def next_failover_route(
    config: Mapping[str, Any],
    current_route: str,
    availability: Mapping[str, bool],
    health: Mapping[str, str],
    *,
    tried: Sequence[str] = (),
    require_vision: bool = False,
) -> str:
    norm = normalize_agent_routing(config)
    if norm["mode"] == "pinned":
        return ""
    excluded = set(tried)
    if current_route:
        excluded.add(current_route)
    candidates = eligible_routes(
        norm,
        availability,
        health,
        is_failover=True,
        exclude=tuple(excluded),
        require_vision=require_vision,
    )
    return candidates[0] if candidates else ""


_VISION_PROMPT_RE = re.compile(
    r"\b(?:"
    r"highlight|point\s+to|circle|spotlight|annotate|callout|draw|pin\s+(?:a\s+)?(?:note|mark)|show\s+me\s+where|"
    r"colou?r|red|green|blue|yellow|orange|purple|icon|logo|image|picture|photo|chart|graph|diagram|screenshot|"
    r"thumbnail|video|player|fullscreen|full\s+screen|play\s+button|canvas|look(?:s|ing)?\s+like|"
    r"what(?:'s|\s+is|\s+does)\s+(?:on\s+)?(?:my\s+|the\s+)?screen|"
    r"monitor\s*[12]|display\s*[12]|screen\s*[12]|(?:second|other|left|right)\s+(?:monitor|display|screen)"
    r")\b",
    re.I,
)
_UIA_SPARSE_APPS = frozenset({
    "chrome", "edge", "firefox", "brave", "vivaldi", "opera",
    "electron", "spotify", "discord", "vlc", "mpv", "code", "vscode", "obs", "figma",
})
VISION_UNAVAILABLE_NOTICE = (
    "Using Antigravity (controls + OCR only) — no vision route is active. "
    "Check Gemini screen sharing or sign in to Codex for screen vision."
)
VISION_PINNED_NOTICE = (
    "Pinned to Antigravity (controls + OCR only) — switch to Auto or a vision route for screen vision."
)


def task_prefers_vision(
    goal: str,
    *,
    controls_count: int | None = None,
    app: str = "",
) -> tuple[bool, str]:
    """Detect whether a task or observed surface benefits from full-desktop vision."""
    text = " ".join(str(goal or "").split())
    if text and _VISION_PROMPT_RE.search(text):
        return True, "visual_prompt"
    if controls_count is not None and int(controls_count) <= 4:
        app_low = str(app or "").strip().casefold()
        if app_low in _UIA_SPARSE_APPS:
            return True, "uia_sparse"
    return False, ""


def select_preferred_route(
    config: Mapping[str, Any],
    availability: Mapping[str, bool],
    health: Mapping[str, str],
    *,
    prefer_vision: bool = False,
    gemini_images: bool = True,
) -> tuple[str, str]:
    """Select the best eligible route, preferring vision when requested without bypassing pin or Paid Opt-In."""
    norm = normalize_agent_routing(config)
    ranked = eligible_routes(norm, availability, health)
    if not ranked or not prefer_vision:
        return (ranked[0] if ranked else ""), ""

    # A configured key is not consent to send images. A capability preference
    # must also respect the user's limit on automatic paid fallback.
    first = ranked[0]
    for rid in ranked:
        if not route_supports_vision(rid) or (rid in GEMINI_ROUTES and not gemini_images):
            continue
        if rid != first and is_paid_route(rid) and not norm["routes"][rid]["allow_paid_fallback"]:
            continue
        return rid, ""
    if first in GEMINI_ROUTES:
        return first, "Gemini uses text and local OCR only. Change screen sharing in Controls for images."
    return first, VISION_PINNED_NOTICE if norm["mode"] == "pinned" else VISION_UNAVAILABLE_NOTICE
