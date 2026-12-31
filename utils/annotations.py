"""Skydive-style on-screen visual annotations: schema, safety, and placement geometry.

Pure-Python coordinate resolver and 4-side collision-free callout layout engine
(adapted from OpenSky's label.js + Freefall's draw.py safety guards). Produces
physical virtual-desktop pixel dicts consumed by CommandPanel & AssistantAnnotations.qml.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time
from typing import Any, Mapping, Sequence

from utils.screen_privacy import scrub
from utils.freefall.draw import DrawBudget, asks_for_secret, strip_links


ANNOTATION_KINDS = ("box", "arrow", "callout", "circle", "step", "erase", "clear")
ANNOTATION_COLORS = ("aurora", "blue", "cyan", "green", "amber", "red", "purple")
ANNOTATION_PLACEMENTS = ("auto", "above", "below", "left", "right")
ANNOTATION_TTL_SECONDS = 45.0
ANCHOR_CHECK_SECONDS = .30
MAX_ANNOTATIONS_PER_TURN = 8
MAX_ACTIVE_ANNOTATIONS = 12
MAX_TEXT_CHARS = 160

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
_COLOR_ALIASES = {
    "aurora": "aurora",
    "default": "aurora",
    "blue": "blue",
    "indigo": "blue",
    "cyan": "cyan",
    "teal": "cyan",
    "mint": "cyan",
    "green": "green",
    "amber": "amber",
    "orange": "amber",
    "yellow": "amber",
    "red": "red",
    "pink": "purple",
    "purple": "purple",
    "violet": "purple",
}

FREEFALL_DRAW_VERBS = frozenset({
    "box", "highlight", "circle", "ellipse", "arrow", "label", "card", "text", "clear", "erase",
    "el_box", "el_highlight", "el_circle", "el_ellipse", "el_arrow", "el_label", "el_card", "step", "el_step",
})


def normalize_color(value: object) -> str:
    if not isinstance(value, str):
        return "aurora"
    return _COLOR_ALIASES.get(value.strip().lower(), "aurora")


def normalize_placement(value: object) -> str:
    if not isinstance(value, str):
        return "auto"
    cleaned = value.strip().lower()
    return cleaned if cleaned in ANNOTATION_PLACEMENTS else "auto"


def sanitize_text(value: object) -> str:
    """Strip markdown links, collapse control chars, bound length, and refuse secret prompts."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Annotation text must be a string.")
    cleaned = strip_links(value).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = " ".join(part.strip() for part in cleaned.splitlines() if part.strip())
    cleaned = "".join(ch for ch in cleaned if ch.isprintable()).strip()
    if scrub(cleaned) != cleaned or asks_for_secret(cleaned):
        raise ValueError("Annotations may never contain credentials or ask for passwords, PINs, or verification codes.")
    if len(cleaned) > MAX_TEXT_CHARS:
        cleaned = cleaned[: MAX_TEXT_CHARS - 1].rstrip() + "…"
    return cleaned


def _coerce_num(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _view_monitors(view: Any) -> list[dict[str, Any]]:
    prompt = getattr(view, "prompt", None) or {}
    raw_monitors = prompt.get("monitors") or ()
    out: list[dict[str, Any]] = []
    for idx, mon in enumerate(raw_monitors, start=1):
        if isinstance(mon, Mapping):
            rect = mon.get("rect")
            if isinstance(rect, (list, tuple)) and len(rect) == 4:
                out.append({
                    "number": int(mon.get("number") or idx),
                    "rect": [int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])],
                })
    if out:
        return out
    bounds = getattr(view, "bounds", None) or ()
    if len(bounds) == 4:
        l, t, r, b = (int(v) for v in bounds)
        return [{"number": 1, "rect": [l, t, max(l + 1, r), max(t + 1, b)]}]
    return [{"number": 1, "rect": [0, 0, 1920, 1080]}]


def _monitor_for_point(px: int, py: int, monitors: Sequence[Mapping[str, Any]]) -> tuple[int, tuple[int, int, int, int]]:
    for mon in monitors:
        ml, mt, mr, mb = mon["rect"]
        if ml <= px < mr and mt <= py < mb:
            return int(mon["number"]), (ml, mt, mr, mb)
    raise ValueError("Annotation target is outside the visible monitors.")


def _clip_target(rect, bounds):
    x, y, w, h = rect
    l, t, r, b = bounds
    x1, y1 = max(x, l), max(y, t)
    x2, y2 = min(x + w, r), min(y + h, b)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Annotation target is no longer visible.")
    return [x1, y1, x2 - x1, y2 - y1]


def _check_grid(*values):
    if any(n < 0 or n > 1000 for n in values):
        raise ValueError("Annotation coordinates must be on the current image.")


def _grid_point_to_physical(view: Any, gx: float, gy: float) -> tuple[int, int]:
    bounds = getattr(view, "bounds", None) or (0, 0, 1920, 1080)
    l, t, r, b = (int(v) for v in bounds)
    _check_grid(gx, gy)
    gx_c = float(gx)
    gy_c = float(gy)
    px = l + round(gx_c * max(1, r - l) / 1000.0)
    py = t + round(gy_c * max(1, b - t) / 1000.0)
    return max(l, min(r - 1, px)), max(t, min(b - 1, py))


def _grid_rect_to_physical(view: Any, gx: float, gy: float, gw: float, gh: float) -> list[int]:
    bounds = getattr(view, "bounds", None) or (0, 0, 1920, 1080)
    l, t, r, b = (int(v) for v in bounds)
    span_w = max(1, r - l)
    span_h = max(1, b - t)
    _check_grid(gx, gy, gw, gh)
    x1, y1 = _grid_point_to_physical(view, gx, gy)
    width = max(12, round(gw * span_w / 1000.0))
    height = max(12, round(gh * span_h / 1000.0))
    return _clip_target([x1, y1, width, height], (l, t, r, b))


def _element_physical_rect(view: Any, elem_id: int) -> list[int] | None:
    hits = getattr(view, "hits", None) or {}
    hit = hits.get(int(elem_id))
    if hit is None or not getattr(hit, "rect", None) or len(hit.rect) != 4:
        return None
    x, y, w, h = (int(v) for v in hit.rect)
    return [x, y, w, h] if w > 0 and h > 0 else None


def _estimate_pill_size(text: str) -> tuple[int, int]:
    """Estimate compact physical dimensions for an Aurora Glass callout pill."""
    max_w = 300
    chars_per_line = 34
    length = max(1, len(text))
    lines = max(1, min(5, math.ceil(length / chars_per_line)))
    if lines == 1:
        width = max(84, min(max_w, round(length * 8.2) + 28))
    else:
        avg_chars = min(chars_per_line, math.ceil(length / lines) + 2)
        width = max(140, min(max_w, round(avg_chars * 8.0) + 28))
    height = max(36, lines * 21 + 16)
    return int(width), int(height)


def _rects_overlap(a: Sequence[int], b: Sequence[int], pad: int = 6) -> bool:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    return not (
        ax1 + aw + pad <= bx1
        or bx1 + bw + pad <= ax1
        or ay1 + ah + pad <= by1
        or by1 + bh + pad <= ay1
    )


def _clamp_rect(x: int, y: int, w: int, h: int, mon_rect: tuple[int, int, int, int], margin: int = 12) -> list[int]:
    ml, mt, mr, mb = mon_rect
    w_fit = min(w, max(40, (mr - ml) - 2 * margin))
    h_fit = min(h, max(28, (mb - mt) - 2 * margin))
    cx = max(ml + margin, min(mr - w_fit - margin, x))
    cy = max(mt + margin, min(mb - h_fit - margin, y))
    return [int(cx), int(cy), int(w_fit), int(h_fit)]


def _place_pill_relative(
    target_rect: Sequence[int],
    pill_w: int,
    pill_h: int,
    mon_rect: tuple[int, int, int, int],
    placement: str,
    occupied: Sequence[Sequence[int]],
    *,
    gap: int = 34,
) -> tuple[list[int], str]:
    """4-side collision-free placement (OpenSky label.js pattern)."""
    tx, ty, tw, th = (int(v) for v in target_rect)
    tcx = tx + tw // 2
    tcy = ty + th // 2
    ml, mt, mr, mb = mon_rect
    margin = 12

    default_order = ("above", "below", "right", "left")
    if placement in default_order:
        order = (placement,) + tuple(side for side in default_order if side != placement)
    else:
        order = default_order

    def raw_pos(side: str) -> tuple[int, int]:
        if side == "above":
            return tcx - pill_w // 2, ty - gap - pill_h
        if side == "below":
            return tcx - pill_w // 2, ty + th + gap
        if side == "right":
            return tx + tw + gap, tcy - pill_h // 2
        return tx - gap - pill_w, tcy - pill_h // 2

    best_rect = None
    best_side = order[0]
    best_score = float("inf")

    for rank, side in enumerate(order):
        rx, ry = raw_pos(side)
        fits_unclamped = (
            rx >= ml + margin
            and ry >= mt + margin
            and rx + pill_w <= mr - margin
            and ry + pill_h <= mb - margin
        )
        cand = _clamp_rect(rx, ry, pill_w, pill_h, mon_rect, margin=margin)
        covers_target = _rects_overlap(cand, target_rect, pad=4)
        occ_hits = sum(1 for occ in occupied if _rects_overlap(cand, occ, pad=6))
        score = (
            (1000 if covers_target else 0)
            + (200 * occ_hits)
            + (40 if not fits_unclamped else 0)
            + rank
        )
        if score < best_score:
            best_score = score
            best_rect = cand
            best_side = side
            if score == rank:
                break

    assert best_rect is not None
    if best_score >= 200:
        # Dense toolbars often need a second row of hints. Search bounded
        # lanes around the target before allowing two labels to overlap.
        for lane in range(1, min(12, len(occupied) + 2)):
            for side in order:
                rx, ry = raw_pos(side)
                for sign in (-1, 1):
                    dx, dy = ((sign * lane * (pill_w + 10), 0) if side in ("above", "below")
                              else (0, sign * lane * (pill_h + 10)))
                    candidate = _clamp_rect(rx + dx, ry + dy, pill_w, pill_h, mon_rect, margin)
                    if (not _rects_overlap(candidate, target_rect, pad=4)
                            and not any(_rects_overlap(candidate, occ, pad=6) for occ in occupied)):
                        return candidate, side
    return best_rect, best_side


def _containing_compact_control(view: Any, px: int, py: int) -> list[int] | None:
    """Return the smallest compact UIA control rect (<=420x160) containing (px, py)."""
    hits = getattr(view, "hits", None) or {}
    best_rect: list[int] | None = None
    best_area = float("inf")
    for hit in hits.values():
        rect = getattr(hit, "rect", None)
        if not rect or len(rect) != 4:
            continue
        x, y, w, h = (int(v) for v in rect)
        if not (12 <= w <= 420 and 12 <= h <= 160):
            continue
        if x <= px <= x + w and y <= py <= y + h:
            area = w * h
            if area < best_area:
                best_area = area
                best_rect = [x, y, w, h]
    return best_rect


def _snap_point_to_box_edge(
    start_pt: Sequence[int],
    target_rect: Sequence[int],
    *,
    margin: int = 5,
) -> list[int]:
    """Snap an arrow tip onto the nearest edge of target_rect (+margin px outward)."""
    sx, sy = float(start_pt[0]), float(start_pt[1])
    tx, ty, tw, th = (float(v) for v in target_rect)
    tcx, tcy = tx + tw / 2.0, ty + th / 2.0
    half_w = tw / 2.0 + float(margin)
    half_h = th / 2.0 + float(margin)
    dx, dy = sx - tcx, sy - tcy
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return [int(round(tcx)), int(round(ty - margin))]
    t_x = (half_w / abs(dx)) if abs(dx) > 1e-3 else float("inf")
    t_y = (half_h / abs(dy)) if abs(dy) > 1e-3 else float("inf")
    t = min(t_x, t_y)
    # If start_pt is already inside the expanded box, clamp to the nearest outer edge.
    if t > 1.0:
        if t_x <= t_y:
            return [int(round(tcx + (half_w if dx >= 0 else -half_w))), int(round(tcy))]
        return [int(round(tcx)), int(round(tcy + (half_h if dy >= 0 else -half_h)))]
    return [int(round(tcx + dx * t)), int(round(tcy + dy * t))]


def _connector_endpoints(pill_rect: Sequence[int], target_rect: Sequence[int]) -> tuple[list[int], list[int]]:
    """Compute crisp connector line from nearest pill edge midpoint to target point/edge."""
    px, py, pw, ph = (int(v) for v in pill_rect)
    tx, ty, tw, th = (int(v) for v in target_rect)
    pcx, pcy = px + pw // 2, py + ph // 2
    tcx, tcy = tx + tw // 2, ty + th // 2

    # Nearest edge of pill facing the target center
    dx = tcx - pcx
    dy = tcy - pcy
    if abs(dx) * ph > abs(dy) * pw:
        sx = px + pw if dx > 0 else px
        sy = max(py + 8, min(py + ph - 8, tcy))
    else:
        sx = max(px + 12, min(px + pw - 12, tcx))
        sy = py + ph if dy > 0 else py

    # For point-sized targets, land right on (tcx, tcy); for controls/boxes,
    # snap cleanly 5 px outside the nearest bounding edge so arrowheads never cover text.
    if tw <= 10 and th <= 10:
        ex, ey = tcx, tcy
    else:
        ex, ey = _snap_point_to_box_edge((sx, sy), target_rect, margin=5)
    return [int(sx), int(sy)], [int(ex), int(ey)]


def validate_raw_annotations(raw: object) -> list[dict[str, Any]]:
    """Lightweight schema check for model output before view resolution."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("annotations must be a list.")
    if len(raw) > MAX_ANNOTATIONS_PER_TURN:
        raise ValueError(f"At most {MAX_ANNOTATIONS_PER_TURN} annotations allowed per turn.")
    cleaned: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("Each annotation must be an object.")
        kind = str(item.get("kind") or "").strip().lower()
        if kind not in ANNOTATION_KINDS:
            raise ValueError(f"Unsupported annotation kind: {kind!r}")
        cleaned.append(dict(item, kind=kind))
    return cleaned


def from_freefall_command(cmd: Any, view: Any) -> dict[str, Any]:
    """Adapt a parsed Freefall draw Command (box/circle/ellipse/step/arrow/label/card/text/erase/clear) to our schema."""
    verb = str(getattr(cmd, "verb", "") or "").lower()
    args = dict(getattr(cmd, "args", None) or {})
    if verb == "clear":
        return {"kind": "clear"}
    if verb == "erase":
        target_id = args.get("id")
        if isinstance(target_id, str) and target_id.strip():
            return {"kind": "erase", "id": target_id.strip()}
        return {"kind": "clear"}

    img_size = (getattr(view, "prompt", None) or {}).get("image_size") or ()
    iw = max(1, int(img_size[0])) if len(img_size) == 2 else 1000
    ih = max(1, int(img_size[1])) if len(img_size) == 2 else 1000

    def to_grid_x(val: object) -> float | None:
        n = _coerce_num(val)
        return None if n is None else (n * 1000.0 / iw)

    def to_grid_y(val: object) -> float | None:
        n = _coerce_num(val)
        return None if n is None else (n * 1000.0 / ih)

    elem_id = args.get("el") if verb.startswith("el_") else None
    base = verb[3:] if verb.startswith("el_") else verb
    common: dict[str, Any] = {
        "id": args.get("id"),
        "color": args.get("color", "aurora"),
        "text": args.get("label") or args.get("text") or "",
        "element": elem_id,
        "placement": "auto",
        "pin": bool(args.get("keep")),
        "spotlight": bool(args.get("spotlight")),
    }

    if base == "step":
        number = max(1, min(9, int(args.get("n") or 1)))
        label = str(common["text"] or "Here")
        return {
            **common,
            "kind": "step",
            "stepNumber": number,
            "text": label,
            "arrow": True,
            "curved": True,
            "x": to_grid_x(args.get("x")),
            "y": to_grid_y(args.get("y")),
        }
    if base == "circle":
        if elem_id is not None:
            return {
                **common,
                "kind": "circle",
                "arrow": False,
                "curved": False,
            }
        cx_g = to_grid_x(args.get("x"))
        cy_g = to_grid_y(args.get("y"))
        r_raw = _coerce_num(args.get("r"))
        if cx_g is None or cy_g is None or r_raw is None or r_raw <= 0:
            raise ValueError("circle requires X Y R or #N.")
        rx_g = r_raw * 1000.0 / iw
        ry_g = r_raw * 1000.0 / ih
        gx = max(0.0, cx_g - rx_g)
        gy = max(0.0, cy_g - ry_g)
        gw = max(1.0, min(1000.0 - gx, rx_g * 2.0))
        gh = max(1.0, min(1000.0 - gy, ry_g * 2.0))
        return {
            **common,
            "kind": "circle",
            "x": gx,
            "y": gy,
            "w": gw,
            "h": gh,
            "arrow": False,
            "curved": False,
        }
    if base == "ellipse":
        return {
            **common,
            "kind": "circle",
            "x": to_grid_x(args.get("x")),
            "y": to_grid_y(args.get("y")),
            "w": to_grid_x(args.get("w")),
            "h": to_grid_y(args.get("h")),
            "arrow": False,
            "curved": False,
        }
    if base in ("box", "highlight"):
        return {
            **common,
            "kind": "box",
            "x": to_grid_x(args.get("x")),
            "y": to_grid_y(args.get("y")),
            "w": to_grid_x(args.get("w")),
            "h": to_grid_y(args.get("h")),
            "arrow": False,
            "curved": False,
        }
    if base == "arrow":
        return {
            **common,
            "kind": "arrow",
            "x": to_grid_x(args.get("x1")),
            "y": to_grid_y(args.get("y1")),
            "x2": to_grid_x(args.get("x2")),
            "y2": to_grid_y(args.get("y2")),
            "arrow": True,
            "curved": not bool(args.get("straight")),
        }
    if base in ("label", "card", "text"):
        return {
            **common,
            "kind": "callout",
            "x": to_grid_x(args.get("x")),
            "y": to_grid_y(args.get("y")),
            "arrow": base != "text",
            "curved": True,
        }
    raise ValueError(f"Unsupported draw verb: {verb}")


def resolve_annotation(
    raw: Mapping[str, Any],
    view: Any,
    *,
    occupied_pills: Sequence[Sequence[int]] = (),
    auto_id: str = "m1",
) -> dict[str, Any] | None:
    """Resolve one model annotation dict into physical virtual-desktop pixel coordinates."""
    kind = str(raw.get("kind") or "").strip().lower()
    if kind in ("clear", "erase"):
        return None
    if kind not in ("box", "arrow", "callout", "circle", "step"):
        raise ValueError(f"Unsupported annotation kind: {kind!r}")

    raw_id = raw.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        mark_id = raw_id.strip()
        if not _ID_RE.fullmatch(mark_id):
            mark_id = auto_id
    else:
        mark_id = auto_id

    text = sanitize_text(raw.get("text"))
    color = normalize_color(raw.get("color"))
    placement = normalize_placement(raw.get("placement"))
    spotlight = bool(raw.get("spotlight", False))
    pin = bool(raw.get("pin", False))
    raw_step = raw.get("stepNumber") if raw.get("stepNumber") is not None else raw.get("step_number")
    if isinstance(raw_step, int) and not isinstance(raw_step, bool):
        step_num = max(1, min(9, raw_step)) if kind == "step" else 0
    else:
        step_num = 1 if kind == "step" else 0
    monitors = _view_monitors(view)

    elem_raw = raw.get("element")
    elem_rect: list[int] | None = None
    if isinstance(elem_raw, int) and not isinstance(elem_raw, bool) and elem_raw > 0:
        elem_rect = _element_physical_rect(view, elem_raw)
        if elem_rect is None:
            raise ValueError("This control is missing from the current view.")

    gx, gy = _coerce_num(raw.get("x")), _coerce_num(raw.get("y"))
    gw, gh = _coerce_num(raw.get("w")), _coerce_num(raw.get("h"))
    gx2, gy2 = _coerce_num(raw.get("x2")), _coerce_num(raw.get("y2"))

    if kind == "box":
        if elem_rect is not None:
            rect = elem_rect
        elif gx is not None and gy is not None and gw is not None and gh is not None and gw > 0 and gh > 0:
            rect = _grid_rect_to_physical(view, gx, gy, gw, gh)
        else:
            raise ValueError("Box annotation needs element #N or x, y, w, h.")
        cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
        screen_num, mon_rect = _monitor_for_point(cx, cy, monitors)
        rect = _clip_target(rect, mon_rect)
        label_rect = None
        start = end = None
        want_arrow = bool(raw.get("arrow")) if raw.get("arrow") is not None else False
        placed_side = placement
        if text:
            pw, ph = _estimate_pill_size(text)
            label_rect, placed_side = _place_pill_relative(
                rect, pw, ph, mon_rect, placement, occupied_pills, gap=14
            )
            if want_arrow:
                start, end = _connector_endpoints(label_rect, rect)
        return {
            "id": mark_id,
            "kind": "box",
            "screen": screen_num,
            "rect": rect,
            "start": start,
            "end": end,
            "labelRect": label_rect,
            "text": text,
            "color": color,
            "placement": placed_side,
            "arrow": bool(want_arrow and start is not None and end is not None),
            "curved": bool(raw.get("curved")) if raw.get("curved") is not None else False,
            "stepNumber": 0,
            "spotlight": spotlight,
            "pin": pin,
        }

    if kind == "circle":
        if elem_rect is not None:
            rect = elem_rect
        elif gx is not None and gy is not None and gw is not None and gh is not None and gw > 0 and gh > 0:
            rect = _grid_rect_to_physical(view, gx, gy, gw, gh)
        elif gx is not None and gy is not None:
            px, py = _grid_point_to_physical(view, gx, gy)
            matched_ctrl = _containing_compact_control(view, px, py)
            rect = matched_ctrl if matched_ctrl is not None else [px - 36, py - 36, 72, 72]
        else:
            raise ValueError("Circle annotation needs element #N or x, y (with optional w, h).")
        cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
        screen_num, mon_rect = _monitor_for_point(cx, cy, monitors)
        rect = _clip_target(rect, mon_rect)
        label_rect = None
        start = end = None
        want_arrow = bool(raw.get("arrow")) if raw.get("arrow") is not None else False
        placed_side = placement
        if text:
            pw, ph = _estimate_pill_size(text)
            label_rect, placed_side = _place_pill_relative(
                rect, pw, ph, mon_rect, placement, occupied_pills, gap=16
            )
            if want_arrow:
                start, end = _connector_endpoints(label_rect, rect)
        return {
            "id": mark_id,
            "kind": "circle",
            "screen": screen_num,
            "rect": rect,
            "targetRect": rect,
            "start": start,
            "end": end,
            "labelRect": label_rect,
            "text": text,
            "color": color,
            "placement": placed_side,
            "arrow": bool(want_arrow and start is not None and end is not None),
            "curved": bool(raw.get("curved")) if raw.get("curved") is not None else False,
            "stepNumber": 0,
            "spotlight": spotlight,
            "pin": pin,
        }

    if kind == "step":
        box_rect: list[int] | None = None
        if elem_rect is not None:
            box_rect = elem_rect
            target_rect = elem_rect
            tcx, tcy = elem_rect[0] + elem_rect[2] // 2, elem_rect[1] + elem_rect[3] // 2
        elif gx is not None and gy is not None and gw is not None and gh is not None and gw > 0 and gh > 0:
            box_rect = _grid_rect_to_physical(view, gx, gy, gw, gh)
            target_rect = box_rect
            tcx, tcy = box_rect[0] + box_rect[2] // 2, box_rect[1] + box_rect[3] // 2
        elif gx is not None and gy is not None:
            tcx, tcy = _grid_point_to_physical(view, gx, gy)
            matched_ctrl = _containing_compact_control(view, tcx, tcy)
            if matched_ctrl is not None:
                box_rect = matched_ctrl
                target_rect = matched_ctrl
            else:
                target_rect = [tcx - 16, tcy - 16, 32, 32]
        else:
            raise ValueError("Step annotation needs element #N or (x, y).")
        screen_num, mon_rect = _monitor_for_point(tcx, tcy, monitors)
        target_rect = _clip_target(target_rect, mon_rect)
        if box_rect is not None:
            box_rect = _clip_target(box_rect, mon_rect)
        want_arrow = True if raw.get("arrow") is None else bool(raw.get("arrow"))
        curved = True if raw.get("curved") is None else bool(raw.get("curved"))
        label_rect = None
        start = end = None
        placed_side = placement
        if text:
            pw, ph = _estimate_pill_size(text)
            label_rect, placed_side = _place_pill_relative(
                target_rect, pw, ph, mon_rect, placement, occupied_pills, gap=36 if want_arrow else 16
            )
            if want_arrow:
                start, end = _connector_endpoints(label_rect, target_rect)
        return {
            "id": mark_id,
            "kind": "step",
            "screen": screen_num,
            "rect": box_rect,
            "targetRect": target_rect,
            "start": start,
            "end": end,
            "labelRect": label_rect,
            "text": text,
            "color": color,
            "placement": placed_side,
            "arrow": bool(want_arrow and start is not None and end is not None),
            "curved": curved if (want_arrow and start is not None and end is not None) else False,
            "stepNumber": step_num,
            "spotlight": spotlight,
            "pin": pin,
        }

    if kind == "arrow":
        snap_box: list[int] | None = None
        if elem_rect is not None:
            snap_box = elem_rect
            ex, ey = elem_rect[0] + elem_rect[2] // 2, elem_rect[1] + elem_rect[3] // 2
            if gx is not None and gy is not None:
                sx, sy = _grid_point_to_physical(view, gx, gy)
            else:
                sx, sy = ex - 90, ey - 70
        elif gx is not None and gy is not None and gx2 is not None and gy2 is not None:
            sx, sy = _grid_point_to_physical(view, gx, gy)
            ex, ey = _grid_point_to_physical(view, gx2, gy2)
            snap_box = _containing_compact_control(view, ex, ey)
        else:
            raise ValueError("Arrow annotation needs (x, y) and (x2, y2) or element #N.")
        # The actual target determines the screen. An arrowhead snapped
        # outside its edge must never change its owner at a display seam.
        screen_num, mon_rect = _monitor_for_point(ex, ey, monitors)
        target = _clip_target(snap_box or [ex - 3, ey - 3, 6, 6], mon_rect)
        if snap_box is not None:
            ex, ey = _snap_point_to_box_edge((sx, sy), target, margin=5)
        ml, mt, mr, mb = mon_rect
        sx = max(ml + 8, min(mr - 8, sx))
        sy = max(mt + 8, min(mb - 8, sy))
        ex = max(ml + 4, min(mr - 4, ex))
        ey = max(mt + 4, min(mb - 4, ey))
        label_rect = None
        placed_side = placement
        if text:
            pw, ph = _estimate_pill_size(text)
            # Place optional text near the tail (sx, sy) away from the tip (ex, ey).
            tail_hint = placement
            if tail_hint == "auto":
                if abs(sx - ex) >= abs(sy - ey):
                    tail_hint = "left" if sx < ex else "right"
                else:
                    tail_hint = "above" if sy < ey else "below"
            tip_guard = list(occupied_pills) + [[ex - 16, ey - 16, 32, 32]]
            label_rect, placed_side = _place_pill_relative(
                [sx - 4, sy - 4, 8, 8], pw, ph, mon_rect, tail_hint, tip_guard, gap=12
            )
        curved = True if raw.get("curved") is None else bool(raw.get("curved"))
        return {
            "id": mark_id,
            "kind": "arrow",
            "screen": screen_num,
            "rect": None,
            "targetRect": target,
            "start": [int(sx), int(sy)],
            "end": [int(ex), int(ey)],
            "labelRect": label_rect,
            "text": text,
            "color": color,
            "placement": placed_side,
            "arrow": True,
            "curved": curved,
            "stepNumber": 0,
            "spotlight": spotlight,
            "pin": pin,
        }

    # kind == "callout" (floating text or relative callout with optional arrow)
    if not text:
        raise ValueError("Callout annotation requires non-empty text.")
    want_arrow = True if raw.get("arrow") is None else bool(raw.get("arrow"))
    curved = True if raw.get("curved") is None else bool(raw.get("curved"))
    if elem_rect is not None:
        target_rect = elem_rect
        tcx, tcy = elem_rect[0] + elem_rect[2] // 2, elem_rect[1] + elem_rect[3] // 2
    elif gx is not None and gy is not None:
        tcx, tcy = _grid_point_to_physical(view, gx, gy)
        matched_ctrl = _containing_compact_control(view, tcx, tcy) if want_arrow else None
        target_rect = matched_ctrl if matched_ctrl is not None else [tcx - 3, tcy - 3, 6, 6]
    else:
        raise ValueError("Callout annotation needs element #N or (x, y).")

    screen_num, mon_rect = _monitor_for_point(tcx, tcy, monitors)
    target_rect = _clip_target(target_rect, mon_rect)
    pw, ph = _estimate_pill_size(text)

    if not want_arrow and elem_rect is None and placement == "auto":
        # Pure floating text anchored neatly near (tcx, tcy) without an arrow.
        cand = _clamp_rect(tcx - pw // 2, tcy - ph // 2, pw, ph, mon_rect, margin=12)
        if any(_rects_overlap(cand, occ, pad=6) for occ in occupied_pills):
            cand, placed_side = _place_pill_relative(
                target_rect, pw, ph, mon_rect, "auto", occupied_pills, gap=14
            )
        else:
            placed_side = "auto"
        return {
            "id": mark_id,
            "kind": "callout",
            "screen": screen_num,
            "rect": None,
            "start": None,
            "end": None,
            "labelRect": cand,
            "text": text,
            "color": color,
            "placement": placed_side,
            "arrow": False,
            "curved": False,
            "stepNumber": 0,
            "spotlight": spotlight,
            "pin": pin,
        }

    label_rect, placed_side = _place_pill_relative(
        target_rect,
        pw,
        ph,
        mon_rect,
        placement,
        occupied_pills,
        gap=36 if want_arrow else 14,
    )
    start, end = _connector_endpoints(label_rect, target_rect) if want_arrow else (None, None)
    return {
        "id": mark_id,
        "kind": "callout",
        "screen": screen_num,
        "rect": None,
        "targetRect": target_rect,
        "start": start,
        "end": end,
        "labelRect": label_rect,
        "text": text,
        "color": color,
        "placement": placed_side,
        "arrow": want_arrow,
        "curved": curved if want_arrow else False,
        "stepNumber": 0,
        "spotlight": spotlight,
        "pin": pin,
    }


def apply_annotations(
    existing: Sequence[Mapping[str, Any]],
    raw_items: Sequence[Mapping[str, Any]],
    view: Any,
    *,
    budget: DrawBudget | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Apply a batch of annotation specs to existing marks, returning (marks, summary)."""
    items = validate_raw_annotations(list(raw_items))
    marks: list[dict[str, Any]] = [dict(m) for m in existing]
    if not items:
        return marks, ""

    if budget is not None:
        budget.new_turn()

    cleared = False
    erased = False
    added = 0
    seq = len(marks)
    now = time.monotonic()
    for item in items:
        if item["kind"] == "clear":
            marks.clear()
            if budget is not None:
                budget.cleared()
            cleared = True
            continue
        if item["kind"] == "erase":
            target_id = str(item.get("id") or "").strip()
            if target_id:
                before_len = len(marks)
                marks = [m for m in marks if str(m.get("id") or "") != target_id]
                if len(marks) < before_len:
                    erased = True
            else:
                marks.clear()
                if budget is not None:
                    budget.cleared()
                cleared = True
            continue
        occupied = [m["labelRect"] for m in marks if m.get("labelRect") and m.get("id") != item.get("id")]
        seq += 1
        try:
            resolved = resolve_annotation(item, view, occupied_pills=occupied, auto_id=f"m{seq}")
        except ValueError:
            continue
        if resolved is None:
            continue
        if type(item.get("element")) is int and item["element"] > 0:
            resolved["element"] = item["element"]
        if budget is not None:
            fake_cmd = type("_Cmd", (), {"verb": resolved["kind"], "args": {"id": resolved["id"]}})()
            if budget.check(fake_cmd, now) is not None:
                break
        # Update in-place if an existing mark shares the same id.
        replaced = False
        for idx, prev in enumerate(marks):
            if prev.get("id") == resolved["id"]:
                marks[idx] = resolved
                replaced = True
                break
        if not replaced:
            if len(marks) >= MAX_ACTIVE_ANNOTATIONS:
                evict_idx = next((i for i, m in enumerate(marks) if not m.get("pin")), 0)
                marks.pop(evict_idx)
            marks.append(resolved)
        added += 1

    if added:
        unit = "mark" if added == 1 else "marks"
        return marks, f"Verified · Placed {added} on-screen {unit}"
    if erased:
        return marks, "Verified · Removed on-screen mark"
    if cleared:
        return marks, "Verified · Cleared on-screen annotations"
    return marks, ""


@dataclass(frozen=True)
class Anchor:
    """Local geometry only. No screenshots, text, titles or UIA handles retained."""
    window: Any
    bounds: tuple
    point: tuple


_DESKTOP_SHELL_APPS = frozenset({
    "explorer", "progman", "workerw", "shellexperiencehost", "desktop",
})


def bind_anchors_per_mark(view, marks):
    """Anchor marks individually so one desktop/off-window mark never wipes valid sibling marks.

    Returns ``(kept_marks, anchors_tuple, anchor_ids_tuple)``. Unobserved third-party
    app windows still fail closed per mark, while pinned/callout desktop wallpaper notes
    survive cleanly unanchored.
    """
    from utils import command_desktop, screen_windows as win
    from utils.command_intents import Unavailable

    owners = getattr(view, "window_bounds", None)
    if owners is None:
        return [dict(m) for m in marks], (), ()

    kept: list[dict[str, Any]] = []
    anchors: list[Anchor] = []
    anchor_ids: list[str] = []
    checked_bounds: dict[Any, tuple] = {}

    for mark in marks:
        rect = mark.get("targetRect") or mark.get("rect")
        if not rect:
            kept.append(dict(mark))
            continue
        x, y, width, height = rect
        point = (x + width // 2, y + height // 2)
        try:
            owner = win.window_at(point)
        except (OSError, Unavailable):
            owner = None

        if owner and owner[:2] in owners:
            hwnd, pid, app, _ = owner
            if mark.get("element"):
                hit = (getattr(view, "hits", None) or {}).get(mark["element"])
                if not hit or (hit.window.hwnd, hit.window.pid) != (hwnd, pid):
                    continue
            bounds = tuple(owners[hwnd, pid])
            if not (bounds[0] <= point[0] < bounds[2] and bounds[1] <= point[1] < bounds[3]):
                continue
            target = command_desktop.Target(hwnd, pid, 0, app)
            try:
                if target not in checked_bounds:
                    checked_bounds[target] = win.bounds(target)
                if checked_bounds[target] != bounds or not win.visible(target, point):
                    continue
            except (OSError, Unavailable):
                continue
            kept.append(dict(mark))
            anchors.append(Anchor(target, bounds, point))
            anchor_ids.append(str(mark.get("id") or ""))
            continue

        # Desktop wallpaper / shell surface (not an unobserved third-party app):
        # allow pinned marks and floating callouts without a window anchor.
        owner_app = str(owner[2] or "").casefold() if owner else ""
        is_desktop_surface = (owner is None) or (owner_app in _DESKTOP_SHELL_APPS)
        if is_desktop_surface and not mark.get("element") and (mark.get("pin") or mark.get("kind") == "callout"):
            kept.append(dict(mark))
            continue

    return kept, tuple(anchors), tuple(anchor_ids)


def bind_anchors(view, marks):
    """Bind a layer to its original visible windows before showing any part of it."""
    from utils import command_desktop, screen_windows as win
    from utils.command_intents import Unavailable

    owners = getattr(view, "window_bounds", None)
    if owners is None:
        # Pure geometry previews and callers without an observed desktop.
        return ()
    anchors = []
    for mark in marks:
        rect = mark.get("targetRect") or mark.get("rect")
        if not rect:
            # Pure floating text has no underlying control.
            continue
        x, y, width, height = rect
        point = (x + width // 2, y + height // 2)
        owner = win.window_at(point)
        if not owner or owner[:2] not in owners:
            raise Unavailable("The highlighted window changed.")
        hwnd, pid, app, _ = owner
        if mark.get("element"):
            hit = view.hits.get(mark["element"])
            if not hit or (hit.window.hwnd, hit.window.pid) != (hwnd, pid):
                raise Unavailable("The highlighted control is covered.")
        bounds = tuple(owners[hwnd, pid])
        if not (bounds[0] <= point[0] < bounds[2] and bounds[1] <= point[1] < bounds[3]):
            raise Unavailable("The highlighted target moved.")
        target = command_desktop.Target(hwnd, pid, 0, app)
        anchors.append(Anchor(target, bounds, point))
    result = tuple(anchors)
    if result and not anchors_current(result):
        raise Unavailable("The highlighted window changed.")
    return result


_ORIG_BIND_ANCHORS = bind_anchors


def anchors_current(anchors):
    """One bounds and identity check per window plus a hit test per pointer."""
    from utils import screen_windows as win
    from utils.command_intents import Unavailable

    checked = set()
    try:
        for anchor in anchors:
            if anchor.window not in checked:
                if win.bounds(anchor.window) != anchor.bounds:
                    return False
                checked.add(anchor.window)
            if not win.visible(anchor.window, anchor.point):
                return False
    except (OSError, Unavailable):
        return False
    return True
