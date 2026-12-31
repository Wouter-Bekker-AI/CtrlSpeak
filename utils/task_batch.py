"""Pure pre-batch static validator for safe multi-action desktop turns.

Adapts OpenSky's pre-batch validation and stale-coordinate rules
(``app/commands.js``, ``app/controls/guard.js``) so CtrlSpeak can execute safe
multi-step chains (e.g. ``click -> type -> press enter``, ``press ctrl+l ->
type -> press enter``, ``open -> type -> press enter``, ``move -> wait -> click``)
in ONE model turn while guaranteeing the entire batch is validated before the
first action sends any input.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

from utils.command_intents import Unavailable


MAX_BATCH_STEPS = 6
MAX_CONSECUTIVE_SCROLLS = 3

# Terminal / interactive verbs that must always run solo (never bundled).
SOLO_VERBS = frozenset({"done", "reply", "say", "inspect"})

# Verbs whose execution can change window focus, layout, or scroll position,
# invalidating coordinates captured prior to the batch.
LAYOUT_MUTATORS = frozenset({
    "click", "double", "drag", "scroll", "open", "window",
    "el_press", "el_type", "el_focus", "press", "type",
})

# Verbs that depend on coordinates or UIA element IDs from the pre-batch frame.
COORD_OR_ELEMENT_VERBS = frozenset({
    "click", "double", "drag", "move", "point",
    "el_press", "el_type", "el_focus",
})


def action_label(cmd: Any) -> str:
    """Short user-facing progress label for live Agent Bar batch narration."""
    verb = str(getattr(cmd, "verb", "") or "").lower()
    args = getattr(cmd, "args", None) or {}
    if verb in ("click", "el_press"):
        return "Right-clicking" if args.get("button") == "right" else "Clicking"
    if verb == "double":
        return "Double-clicking"
    if verb == "move":
        return "Hovering"
    if verb in ("type", "el_type"):
        return "Typing"
    if verb == "el_focus":
        return "Focusing field"
    if verb == "press":
        keys = args.get("keys") or ()
        friendly = {
            "return": "Enter",
            "escape": "Esc",
            "control": "Ctrl",
            "option": "Alt",
            "cmd": "Win",
            "shift": "Shift",
            "space": "Space",
            "tab": "Tab",
            "delete": "Backspace",
            "forwarddelete": "Delete",
        }
        parts = [friendly.get(str(k).lower(), str(k).upper() if len(str(k)) == 1 else str(k).capitalize())
                 for k in keys[:3]]
        label = "+".join(parts)
        return f"Pressing {label}" if label else "Pressing key"
    if verb == "scroll":
        return "Scrolling"
    if verb == "drag":
        return "Dragging"
    if verb == "open":
        return "Opening app"
    if verb == "window":
        return "Arranging window"
    if verb == "wait":
        return "Waiting"
    if verb == "note":
        return "Saving note"
    return verb.capitalize() or "Acting"


def validate_batch(
    raw_lines: Sequence[str],
    view: Any,
    goal: str,
    parse_fn: Callable[[dict[str, Any], Any], Any],
    review_fn: Callable[..., bool],
    *,
    autonomous: bool = False,
    answer_review: bool = False,
    last_field: Any = None,
    key_resolver: Callable[[tuple[str, ...]], Any] | None = None,
    valid_text_fn: Callable[[str], bool] | None = None,
    draw_verbs: frozenset[str] = frozenset(),
) -> list[Any]:
    """Parse and statically validate an entire multi-action batch before Step 1 runs.

    Raises ``Unavailable`` if any action in the batch is malformed, requires
    review while bundled, uses a solo verb mid-batch, or relies on stale
    coordinates after a prior layout-mutating step.
    """
    lines = [str(line) for line in raw_lines if str(line or "").strip()]
    if not lines:
        raise Unavailable("Expected at least one action.")
    if len(lines) > MAX_BATCH_STEPS:
        raise Unavailable(f"Too many batched steps ({len(lines)}; maximum {MAX_BATCH_STEPS}).")

    parsed: list[Any] = []
    focus_established = last_field is not None
    for idx, line in enumerate(lines):
        if focus_established:
            try:
                cmd = parse_fn({"action": line, "expect": "", "review": answer_review}, view, allow_focused_type=True)
            except TypeError:
                cmd = parse_fn({"action": line, "expect": "", "review": answer_review}, view)
        else:
            cmd = parse_fn({"action": line, "expect": "", "review": answer_review}, view)
        parsed.append(cmd)
        if cmd.verb in ("open", "el_focus", "el_press", "click", "double", "press"):
            focus_established = True

    if len(parsed) == 1:
        return parsed

    if answer_review:
        raise Unavailable("Reviewed actions must run alone, not inside a multi-step batch.")

    layout_mutated = False
    non_scroll_mutated = False
    scroll_target: tuple[int, int] | None = None
    scroll_count = 0
    previous_field = last_field
    hits = getattr(view, "hits", None) or {}

    for idx, cmd in enumerate(parsed):
        verb = cmd.verb
        if verb in SOLO_VERBS or verb in draw_verbs:
            raise Unavailable(f"Action '{verb}' must run alone and cannot be bundled in steps.")

        hit = hits.get(cmd.args.get("el")) if verb.startswith("el_") else None
        if review_fn(cmd, goal, hit, previous_field, autonomous=autonomous):
            raise Unavailable(f"Step {idx + 1} ('{verb}') requires review and must run alone.")

        if verb == "press" and key_resolver is not None:
            combo = tuple(cmd.args.get("keys") or ())
            if not key_resolver(combo):
                raise Unavailable("Unsupported shortcut in batch. No steps sent.")

        if verb in ("type", "el_type") and valid_text_fn is not None:
            if not valid_text_fn(cmd.args.get("text", "")):
                raise Unavailable("Invalid text in batch. No steps sent.")

        if verb == "scroll" and bool(cmd.args.get("dx")) == bool(cmd.args.get("dy")):
            raise Unavailable("Choose a vertical or horizontal scroll. No steps sent.")

        if verb == "el_focus" and (not hit or hit.role not in ("edit", "combobox", "document")):
            raise Unavailable("Choose an editable field to focus. No steps sent.")

        # OpenSky stale-coordinate rule: once layout or window focus may have
        # changed, forbid any later coordinate or UIA-ID pointer step in the same batch.
        if layout_mutated and verb in COORD_OR_ELEMENT_VERBS:
            raise Unavailable(
                f"Step {idx + 1} ('{verb}') cannot use pre-batch coordinates after a layout-changing action."
            )

        # Allow up to 3 consecutive identical-target scroll steps in one batch,
        # while still blocking coordinate scrolls after non-scroll layout changes
        # or targeting a different point after scrolling.
        if verb == "scroll":
            target_xy = (int(cmd.args.get("x") or 0), int(cmd.args.get("y") or 0))
            if non_scroll_mutated and (target_xy[0] or target_xy[1]):
                raise Unavailable(
                    f"Step {idx + 1} ('scroll') cannot target pre-batch coordinates after a layout-changing action."
                )
            if scroll_count > 0:
                if target_xy != scroll_target:
                    raise Unavailable(
                        f"Step {idx + 1} ('scroll') cannot target different coordinates after scrolling."
                    )
                if scroll_count >= MAX_CONSECUTIVE_SCROLLS:
                    raise Unavailable(
                        f"Too many consecutive scroll steps in one batch (maximum {MAX_CONSECUTIVE_SCROLLS})."
                    )
            scroll_target = target_xy
            scroll_count += 1
            layout_mutated = True
        elif verb in LAYOUT_MUTATORS:
            layout_mutated = True
            non_scroll_mutated = True
            scroll_target = None
            scroll_count = 0

        if verb == "el_type" and hit is not None:
            previous_field = (hit.identity, hit.role)
        elif verb == "type":
            previous_field = ("focused", "edit")
        elif verb != "wait":
            previous_field = None

    return parsed
