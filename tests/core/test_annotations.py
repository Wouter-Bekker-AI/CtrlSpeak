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


@pytest.mark.parametrize("mark", [
    dict(kind="box", x=725, y=875, w=40, h=30),
    dict(kind="callout", x=700, y=850, text="No screen here"),
    dict(kind="arrow", x=750, y=230, x2=800, y2=900),
    dict(kind="callout", x=-2, y=300, text="Outside"),
    dict(kind="box", x=50, y=1001, w=10, h=10),
    dict(kind="box", element=400, x=100, y=100, w=20, h=20),
])
def test_gaps_out_of_range_points_and_missing_ids_do_not_become_other_targets(mark):
    view = _dual_monitor_view()
    with pytest.raises(ValueError):
        ann.resolve_annotation(mark, view)
    assert ann.apply_annotations([], [mark], view) == ([], "")


def test_target_stays_on_its_monitor_and_at_the_visible_edge_after_snapping():
    view = _dual_monitor_view()
    view.hits[3] = Hit(view.target, "button", "Close", (2560, 0, 34, 30), "close")
    arrow = ann.resolve_annotation(dict(kind="arrow", x=360, y=5, element=3), view)
    assert arrow["screen"] == 2 and all(2560 <= p[0] < 4480 for p in (arrow["start"], arrow["end"]))
    assert arrow["targetRect"] == [2560, 0, 34, 30]
    edge = ann.resolve_annotation(dict(kind="box", x=1000, y=700, w=10, h=10), view)
    assert edge["rect"][0] + edge["rect"][2] == 4480
    view.hits[4] = Hit(view.target, "button", "Partial", (2558, 115, 46, 24), "partial")
    clipped = ann.resolve_annotation(dict(kind="box", element=4), view)
    assert clipped["screen"] == 2 and clipped["rect"] == [2560, 115, 44, 24]


def test_negative_origin_with_zoomed_capture_keeps_pointer_on_left_monitor():
    view = _dual_monitor_view()
    view.prompt["monitors"] = [dict(number=1, rect=[0, 0, 2560, 1440]),
                                dict(number=2, rect=[-1920, -100, 0, 980])]
    view.bounds = (-1580, -80, -980, 420)
    mark = ann.resolve_annotation(dict(kind="callout", x=500, y=500, text="Left"), view)
    assert mark["screen"] == 2 and mark["end"] == [-1280, 170]
    assert mark["labelRect"][0] < 0


def test_dense_lane_placement_keeps_eight_labels_separate():
    view = _dual_monitor_view()
    specs = [dict(kind="callout", element=1, id=f"box{i}", text=f"Step {i} on the timeline")
             for i in range(8)]
    result, _ = ann.apply_annotations([], specs, view)
    assert len(result) == 8
    for index, mark in enumerate(result):
        assert not ann._rects_overlap(mark["labelRect"], mark["targetRect"], pad=0)
        assert not any(ann._rects_overlap(mark["labelRect"], prev["labelRect"], pad=0)
                       for prev in result[:index])


def test_v0161_circle_step_spotlight_pin_erase_and_freefall_draw_parity():
    view = _dual_monitor_view()

    # 1. Circle (element, box, and point), step (1..9), spotlight, and pin resolve cleanly
    circle_el = ann.resolve_annotation(
        {"kind": "circle", "id": "cir1", "element": 1, "text": "Play button", "spotlight": True, "pin": True},
        view,
    )
    assert circle_el["kind"] == "circle" and circle_el["screen"] == 2
    assert circle_el["rect"] == [3200, 500, 64, 48] and circle_el["targetRect"] == [3200, 500, 64, 48]
    assert circle_el["spotlight"] is True and circle_el["pin"] is True and circle_el["stepNumber"] == 0

    circle_pt = ann.resolve_annotation({"kind": "circle", "x": 150, "y": 250, "color": "cyan"}, view)
    assert circle_pt["kind"] == "circle" and circle_pt["screen"] == 1 and circle_pt["rect"][2] == 72

    step_mark = ann.resolve_annotation(
        {"kind": "step", "id": "s2", "stepNumber": 2, "element": 1, "text": "Click Play", "spotlight": True},
        view,
    )
    assert step_mark["kind"] == "step" and step_mark["stepNumber"] == 2
    assert step_mark["rect"] == [3200, 500, 64, 48] and step_mark["targetRect"] == [3200, 500, 64, 48]
    assert step_mark["spotlight"] is True and step_mark["arrow"] is True

    # 2. Erase removes a single mark by id without clearing pinned siblings
    marks, _ = ann.apply_annotations(
        [],
        [
            {"kind": "circle", "id": "keep1", "element": 1, "pin": True, "text": "Pinned"},
            {"kind": "step", "id": "drop1", "stepNumber": 1, "x": 200, "y": 300, "text": "Temporary"},
        ],
        view,
    )
    assert [m["id"] for m in marks] == ["keep1", "drop1"]
    marks, summary = ann.apply_annotations(marks, [{"kind": "erase", "id": "drop1"}], view)
    assert [m["id"] for m in marks] == ["keep1"] and "Removed" in summary

    # 3. Freefall draw commands: circle, ellipse, step, keep, erase
    cmd_cir = parse_all('circle 200 300 40 "Focus here" keep color=orange', width=2048, height=658, space=NORM1000)[0]
    spec_cir = ann.from_freefall_command(cmd_cir, view)
    res_cir = ann.resolve_annotation(spec_cir, view)
    assert res_cir["kind"] == "circle" and res_cir["pin"] is True and res_cir["color"] == "amber"

    cmd_ell = parse_all('ellipse 100 100 120 80 "Area"', width=2048, height=658, space=NORM1000)[0]
    res_ell = ann.resolve_annotation(ann.from_freefall_command(cmd_ell, view), view)
    assert res_ell["kind"] == "circle" and res_ell["text"] == "Area"

    cmd_step = parse_all('step 3 250 300 "Click Save" keep', width=2048, height=658, space=NORM1000)[0]
    res_step = ann.resolve_annotation(ann.from_freefall_command(cmd_step, view), view)
    assert res_step["kind"] == "step" and res_step["stepNumber"] == 3 and res_step["pin"] is True

    cmd_erase = parse_all('erase @keep1', width=2048, height=658, space=NORM1000)[0]
    assert ann.from_freefall_command(cmd_erase, view) == {"kind": "erase", "id": "keep1"}

    # 4. Eviction at MAX_ACTIVE_ANNOTATIONS preserves pinned marks ahead of non-pinned marks
    existing = [{"id": "pin0", "kind": "box", "pin": True, "labelRect": None}] + [
        {"id": f"m{i}", "kind": "box", "pin": False, "labelRect": None}
        for i in range(1, ann.MAX_ACTIVE_ANNOTATIONS)
    ]
    after_evict, _ = ann.apply_annotations(
        existing, [{"kind": "box", "id": "new1", "x": 100, "y": 100, "w": 40, "h": 40}], view
    )
    ids = [m["id"] for m in after_evict]
    assert "pin0" in ids and "new1" in ids and "m1" not in ids


def test_v0162_per_mark_anchoring_preserves_valid_and_pinned_desktop_marks_while_failing_closed_on_other_apps(monkeypatch):
    from utils import screen_windows as win

    view = SimpleNamespace(
        window_bounds={(101, 50): (0, 0, 1000, 800)},
        hits={1: SimpleNamespace(window=SimpleNamespace(hwnd=101, pid=50))},
    )

    def fake_window_at(pt):
        x, y = pt
        if x < 1000 and y < 800:
            return (101, 50, "Notepad", "Notes")
        if x >= 1500:
            return (999, 88, "OtherApp", "Unobserved")
        return (555, 12, "explorer", "Program Manager")  # desktop wallpaper

    monkeypatch.setattr(win, "window_at", fake_window_at)
    monkeypatch.setattr(win, "bounds", lambda target: (0, 0, 1000, 800))
    monkeypatch.setattr(win, "visible", lambda target, pt: True)

    marks = [
        {"id": "m1", "kind": "step", "stepNumber": 1, "element": 1, "rect": [100, 100, 80, 30], "targetRect": [100, 100, 80, 30]},
        {"id": "m2", "kind": "callout", "pin": True, "targetRect": [1200, 100, 10, 10], "text": "Desktop reminder"},
        {"id": "m3", "kind": "box", "rect": [1600, 100, 80, 30], "text": "Unobserved app"},
    ]
    kept, anchors, anchor_ids = ann.bind_anchors_per_mark(view, marks)
    # m1 (valid window mark) and m2 (pinned desktop note) survive; ONLY m3 (unobserved third-party app) is dropped!
    assert [m["id"] for m in kept] == ["m1", "m2"]
    assert len(anchors) == 1 and anchor_ids == ("m1",)

    # Batch containing ONLY marks on an unobserved third-party app still fails closed cleanly!
    kept_bad, anchors_bad, _ = ann.bind_anchors_per_mark(view, [marks[2]])
    assert kept_bad == [] and anchors_bad == ()
