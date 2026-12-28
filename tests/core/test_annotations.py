"""Headless unit tests for Skydive-style on-screen visual annotations (`utils/annotations.py`)."""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from utils import annotations as ann
from utils.freefall.commands import NORM1000, parse_all
from utils.freefall.draw import DrawBudget
from utils.screen_targets import Hit

pytestmark = pytest.mark.core_headless


def _dual_monitor_view():
    target = SimpleNamespace(hwnd=100, pid=200, focus=1, app="Chrome")
    hit_play = Hit(target, "button", "Play", (3200, 500, 64, 48), "play_btn", raw_name="Play")
    hit_top = Hit(target, "button", "TopTab", (2600, 8, 120, 32), "top_tab", raw_name="TopTab")
    return SimpleNamespace(
        target=target,
        bounds=(0, 0, 4480, 1440),
        hits={1: hit_play, 2: hit_top},
        table=SimpleNamespace(elements={1: {}, 2: {}}, get=lambda n: {"n": n, "x": 100, "y": 100, "w": 64, "h": 48}),
        prompt={
            "image_size": [2048, 658],
            "monitors": [
                {"number": 1, "primary": True, "rect": [0, 0, 2560, 1440]},
                {"number": 2, "primary": False, "rect": [2560, 0, 4480, 1080]},
            ],
        },
    )


def test_pure_floating_text_and_relative_callout_with_arrow():
    view = _dual_monitor_view()
    # 1. Pure floating text (callout with arrow=False)
    floating = ann.resolve_annotation(
        {"kind": "callout", "x": 200, "y": 300, "text": "Look at Display 1", "arrow": False, "color": "cyan"},
        view,
    )
    assert floating["kind"] == "callout"
    assert floating["screen"] == 1
    assert floating["arrow"] is False
    assert floating["start"] is None and floating["end"] is None
    assert floating["labelRect"] is not None
    assert floating["color"] == "cyan"

    # 2. Relative callout targeting element #1 on Display 2 (default arrow=True, non-covering!)
    callout = ann.resolve_annotation(
        {"kind": "callout", "element": 1, "text": "Click Play to resume", "placement": "auto"},
        view,
    )
    assert callout["screen"] == 2
    assert callout["arrow"] is True
    assert callout["start"] is not None and callout["end"] is not None
    # Pill must not overlap the target element's rect (3200, 500, 64, 48)
    assert not ann._rects_overlap(callout["labelRect"], [3200, 500, 64, 48], pad=0)
    # Pill must stay clamped inside Display 2 physical rect [2560, 0, 4480, 1080]
    lx, ly, lw, lh = callout["labelRect"]
    assert 2560 <= lx and lx + lw <= 4480
    assert 0 <= ly and ly + lh <= 1080


def test_smart_placement_flips_below_near_top_edge_and_avoids_pill_collision():
    view = _dual_monitor_view()
    # Element #2 sits at y=8 (near top edge of Display 2) -> "above" won't fit -> flips to "below"!
    top_mark = ann.resolve_annotation(
        {"kind": "callout", "element": 2, "text": "Active browser tab", "placement": "auto"},
        view,
    )
    assert top_mark["placement"] == "below"
    assert top_mark["labelRect"][1] >= 40  # Below the top tab (y=8..40)

    # Two callouts at the exact same point must not overlap each other
    marks, summary = ann.apply_annotations(
        [],
        [
            {"kind": "callout", "element": 1, "text": "First note", "placement": "above"},
            {"kind": "callout", "element": 1, "text": "Second note", "placement": "above"},
        ],
        view,
    )
    assert len(marks) == 2
    assert "Placed 2 on-screen marks" in summary
    assert not ann._rects_overlap(marks[0]["labelRect"], marks[1]["labelRect"], pad=0)


def test_box_highlight_and_explicit_directional_arrow():
    view = _dual_monitor_view()
    # Box via element #1 with non-covering caption
    box_el = ann.resolve_annotation(
        {"kind": "box", "element": 1, "text": "Play button", "color": "green"},
        view,
    )
    assert box_el["kind"] == "box"
    assert box_el["screen"] == 2
    assert box_el["rect"] == [3200, 500, 64, 48]
    assert box_el["labelRect"] is not None
    assert not ann._rects_overlap(box_el["labelRect"], box_el["rect"], pad=0)
    assert box_el["color"] == "green"

    # Box via 0-1000 grid coordinates
    box_grid = ann.resolve_annotation(
        {"kind": "box", "x": 600, "y": 200, "w": 100, "h": 100, "color": "amber"},
        view,
    )
    assert box_grid["rect"][0] == round(600 * 4480 / 1000)
    assert box_grid["rect"][2] == round(100 * 4480 / 1000)
    assert box_grid["labelRect"] is None

    # Explicit directional arrow pointing to element #1 with optional tail text
    arrow = ann.resolve_annotation(
        {"kind": "arrow", "x": 680, "y": 250, "element": 1, "text": "Press here", "curved": True, "color": "red"},
        view,
    )
    assert arrow["kind"] == "arrow"
    assert arrow["screen"] == 2
    assert arrow["arrow"] is True and arrow["curved"] is True
    # Arrowhead snaps ~5px outside element #1 [3200, 500, 64, 48] so it never covers button text
    ex, ey = arrow["end"]
    assert not (3200 <= ex <= 3264 and 500 <= ey <= 548)
    assert min(abs(ex - 3200), abs(ex - 3264), abs(ey - 500), abs(ey - 548)) <= 6
    assert arrow["labelRect"] is not None


def test_arrow_and_callout_edge_snapping_for_raw_coords_inside_compact_control():
    view = _dual_monitor_view()
    # Add a huge background panel hit (should NOT trigger compact-control snapping)
    bg_hit = Hit(view.target, "pane", "Document", (2600, 60, 1800, 900), "bg_pane", raw_name="Document")
    view.hits[3] = bg_hit

    # 1. Raw arrow (x2, y2) aimed at the center of compact Play button #1 [3200, 500, 64, 48]
    #    snaps outside the button edge instead of obscuring the label.
    raw_arrow = ann.resolve_annotation(
        {"kind": "arrow", "x": 680, "y": 250, "x2": 721, "y2": 364, "text": "Click Play"},
        view,
    )
    ex, ey = raw_arrow["end"]
    assert not (3200 <= ex <= 3264 and 500 <= ey <= 548)
    assert min(abs(ex - 3200), abs(ex - 3264), abs(ey - 500), abs(ey - 548)) <= 6

    # 2. Raw arrow targeting an empty area inside the huge background pane stays at the exact target point
    bg_arrow = ann.resolve_annotation(
        {"kind": "arrow", "x": 620, "y": 150, "x2": 800, "y2": 600, "text": "Background"},
        view,
    )
    expected_x2 = round(800 * 4480 / 1000)
    expected_y2 = round(600 * 1440 / 1000)
    assert bg_arrow["end"] == [expected_x2, expected_y2]

    # 3. Callout arrow targeting element #1 also stops outside the control box
    callout = ann.resolve_annotation(
        {"kind": "callout", "element": 1, "text": "Resume playback", "placement": "above", "arrow": True},
        view,
    )
    cx, cy = callout["end"]
    assert not (3200 <= cx <= 3264 and 500 <= cy <= 548)


def test_secret_prompt_blocked_links_stripped_id_update_clear_and_freefall_parity():
    view = _dual_monitor_view()
    # Secret phishing text is refused via Freefall's asks_for_secret()
    with pytest.raises(ValueError, match="password"):
        ann.sanitize_text("Please enter your password now")
    # Markdown links are stripped to plain text
    assert ann.sanitize_text("Click [Settings](https://evil.example) here") == "Click Settings here"

    # Batch application supports id replacement, clear, and DrawBudget
    budget = DrawBudget(per_turn=8)
    marks, _ = ann.apply_annotations(
        [],
        [{"kind": "box", "id": "focus", "element": 1, "text": "Step 1"}],
        view,
        budget=budget,
    )
    assert len(marks) == 1 and marks[0]["id"] == "focus" and marks[0]["text"] == "Step 1"

    marks, _ = ann.apply_annotations(
        marks,
        [{"kind": "box", "id": "focus", "element": 1, "text": "Step 2 updated"}],
        view,
        budget=budget,
    )
    assert len(marks) == 1 and marks[0]["text"] == "Step 2 updated"

    marks, summary = ann.apply_annotations(marks, [{"kind": "clear"}], view, budget=budget)
    assert marks == [] and "Cleared" in summary

    # Freefall draw line parity (highlight, arrow, card, clear)
    cmd_box = parse_all('highlight 600 200 100 80 "Video area" color=cyan', width=2048, height=658, space=NORM1000)[0]
    spec = ann.from_freefall_command(cmd_box, view)
    resolved = ann.resolve_annotation(spec, view)
    assert resolved["kind"] == "box" and resolved["text"] == "Video area" and resolved["color"] == "cyan"

    cmd_arrow = parse_all('arrow 100 100 250 250 "Pointing" straight', width=2048, height=658, space=NORM1000)[0]
    spec_a = ann.from_freefall_command(cmd_arrow, view)
    resolved_a = ann.resolve_annotation(spec_a, view)
    assert resolved_a["kind"] == "arrow" and resolved_a["curved"] is False and resolved_a["text"] == "Pointing"
