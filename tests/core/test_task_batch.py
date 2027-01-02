"""Headless unit tests for pre-batch static validation (`utils/task_batch.py`)."""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from utils import annotations as ann, desktop_tasks as tasks, task_batch, task_desktop as desk
from utils.command_intents import Unavailable
from utils.freefall.elements import parse_table
from utils.screen_targets import Hit

pytestmark = pytest.mark.core_headless


def _mock_view():
    target = SimpleNamespace(hwnd=100, pid=200, focus=1, app="Chrome")
    hit = Hit(target, "button", "Search", (100, 100, 80, 32), "search_btn", raw_name="Search")
    table = parse_table({
        "table": "1",
        "frame_seq": 1,
        "frame": [2048, 658],
        "elements": [{"n": 1, "role": "button", "title": "Search", "x": 100, "y": 100, "w": 80, "h": 32}],
    })
    return SimpleNamespace(
        target=target,
        table=table,
        hits={1: hit},
        prompt={"image_size": [2048, 658]},
    )


def _validate(lines, *, goal="Search for weather in Chrome", autonomous=True, answer_review=False):
    return task_batch.validate_batch(
        lines,
        _mock_view(),
        goal,
        tasks.parse_action,
        tasks.review_needed,
        autonomous=autonomous,
        answer_review=answer_review,
        key_resolver=desk.resolve_keys,
        valid_text_fn=desk._valid_type_text,
        draw_verbs=ann.FREEFALL_DRAW_VERBS,
    )


@pytest.mark.parametrize("lines", [
    ["click 300 400", 'type "hello world"', "press enter"],
    ['open "Notepad"', 'type "437.6"', "press ctrl+s"],
    ["move 500 500", "wait 300", "click 500 500"],
    ["click 200 300", "press ctrl+a", "press ctrl+c"],
    ['note "peak 7842-K"', "click 300 400", 'type "7842-K"'],
    ["click 200 300", "scroll 0 0 0 -4"],
])
def test_safe_multi_action_batches_are_accepted(lines):
    cmds = _validate(lines)
    assert len(cmds) == len(lines)


def test_pasted_navigation_authority_comes_from_user_not_model():
    lines = ["press ctrl+l", 'type "https://example.com"', "press enter"]
    assert len(_validate(lines, goal="Go to https://example.com")) == 3
    with pytest.raises(Unavailable, match="review"):
        _validate(lines, goal="Find the weather")


@pytest.mark.parametrize("lines,expected_err", [
    (["press ctrl+enter", "press tab"], "requires review"),
    (["press alt+s", "press tab"], "requires review"),
    (["press ctrl+v", "press enter"], "requires review"),
    (["press ctrl+x", "press tab"], "requires review"),
    (["press enter", "click 200 200"], "pre-batch coordinates"),
    (["press ctrl+tab", "press #1"], "pre-batch coordinates"),
    (['type "filter"', "move 300 200"], "pre-batch coordinates"),
    (["press tab", "scroll 500 600 0 -2"], "pre-batch coordinates"),
    (["click 100 100", "click 200 200"], "pre-batch coordinates"),
    (['open "Notepad"', "click 300 400"], "pre-batch coordinates"),
    (["scroll 500 500 0 -3", "click 500 500"], "pre-batch coordinates"),
    (["click 100 100", "scroll 500 500 0 -3"], "pre-batch coordinates"),
    (["click 100 100", "press #1"], "pre-batch coordinates"),
    (["click 100 100", 'done "All set"'], "must run alone"),
    (["click 100 100", 'reply "Done"'], "must run alone"),
    (["click 100 100", 'say "Continue?"'], "must run alone"),
    (["click 100 100", 'inspect "monitor 2"'], "must run alone"),
    (["click 100 100", 'arrow 100 100 200 200 "Look"'], "must run alone"),
    (["click 100 100", "press alt+f4"], "requires review"),
    (["click 100 100", "press shift+forwarddelete"], "requires review"),
    (["click 100 100", 'type "my password is secret"'], "requires review"),
    (["click 100 100", "press ctrl+alt+forwarddelete"], "Unsupported shortcut"),
    (["click 100 100", 'type "' + ("x" * 2005) + '"'], "No usable action"),
    (["wait 100"] * 7, "Too many batched steps"),
])
def test_unsafe_or_invalid_batches_rejected_before_step_one(lines, expected_err):
    with pytest.raises(Unavailable, match=expected_err):
        _validate(lines)


def test_reviewed_flag_blocks_multi_step_batch_but_allows_solo():
    solo = _validate(["click 100 100"], answer_review=True)
    assert len(solo) == 1
    with pytest.raises(Unavailable, match="Reviewed actions must run alone"):
        _validate(["click 100 100", 'type "hi"'], answer_review=True)
    with pytest.raises(Unavailable, match="Invalid text"):
        task_batch.validate_batch(
            ["click 100 100", 'type "too long"'],
            _mock_view(),
            "Type text",
            tasks.parse_action,
            tasks.review_needed,
            autonomous=True,
            valid_text_fn=lambda text: len(text) <= 3,
        )


def test_action_label_formats_user_facing_batch_narration():
    v = _mock_view()
    assert task_batch.action_label(tasks.parse_action({"action": "click 100 100"}, v)) == "Clicking"
    assert task_batch.action_label(tasks.parse_action({"action": "click 100 100 right"}, v)) == "Right-clicking"
    assert task_batch.action_label(tasks.parse_action({"action": "double 100 100"}, v)) == "Double-clicking"
    assert task_batch.action_label(tasks.parse_action({"action": "move 100 100"}, v)) == "Hovering"
    assert task_batch.action_label(tasks.parse_action({"action": 'type "abc"'}, v)) == "Typing"
    assert task_batch.action_label(tasks.parse_action({"action": "press enter"}, v)) == "Pressing Enter"
    assert task_batch.action_label(tasks.parse_action({"action": "press ctrl+l"}, v)) == "Pressing Ctrl+L"
    assert task_batch.action_label(tasks.parse_action({"action": 'open "Notepad"'}, v)) == "Opening app"
    assert task_batch.action_label(tasks.parse_action({"action": 'window "Move Notepad to screen 2"'}, v)) == "Arranging window"
    assert task_batch.action_label(tasks.parse_action({"action": "wait 300"}, v)) == "Waiting"
    assert task_batch.action_label(tasks.parse_action({"action": 'note "saved"'}, v)) == "Saving note"
    assert task_batch.action_label(tasks.parse_action({"action": "rightclick #1"}, v)) == "Right-clicking"


def test_v0163_consecutive_identical_scroll_batch_limits_and_safety():
    # Up to 3 consecutive identical-target scroll actions are allowed (both pointed and 0,0)
    assert len(_validate(["scroll 500 500 0 -10", "scroll 500 500 0 -10"])) == 2
    assert len(_validate(["scroll 500 500 0 -10", "scroll 500 500 0 -10", "scroll 500 500 0 -10"])) == 3
    assert len(_validate(["scroll 0 0 0 -6", "scroll 0 0 0 -6", "scroll 0 0 0 -6"])) == 3

    # 4th consecutive scroll is rejected
    with pytest.raises(Unavailable, match="Too many consecutive scroll steps"):
        _validate(["scroll 500 500 0 -10"] * 4)

    # Changing scroll coordinates mid-batch is rejected
    with pytest.raises(Unavailable, match="different coordinates"):
        _validate(["scroll 500 500 0 -10", "scroll 200 200 0 -10"])

    # Any pointer/element step after scroll remains strictly forbidden
    with pytest.raises(Unavailable, match="pre-batch coordinates"):
        _validate(["scroll 500 500 0 -10", "scroll 500 500 0 -10", "click 500 500"])
    with pytest.raises(Unavailable, match="pre-batch coordinates"):
        _validate(["scroll 500 500 0 -10", "press #1"])

    # Coordinate scroll after non-scroll layout mutator remains forbidden
    with pytest.raises(Unavailable, match="pre-batch coordinates"):
        _validate(["click 100 100", "scroll 500 500 0 -10"])


def test_v0166_ctrl_t_and_ctrl_l_wikipedia_navigation_batches_pass_without_review():
    goal = "Open up a new tab and go to Wikipedia"
    cmds_t = _validate(["press ctrl+t", 'type "https://www.wikipedia.org"', "press enter"], goal=goal)
    assert [c.verb for c in cmds_t] == ["press", "type", "press"]

    cmds_www = _validate(["press ctrl+t", 'type "www.wikipedia.org"', "press enter"], goal=goal)
    assert [c.verb for c in cmds_www] == ["press", "type", "press"]

    cmds_l = _validate(["press ctrl+l", 'type "https://en.wikipedia.org"', "press enter"], goal=goal)
    assert [c.verb for c in cmds_l] == ["press", "type", "press"]

    # Unrequested domain in ctrl+t batch MUST still require review!
    with pytest.raises(Unavailable, match="requires review"):
        _validate(["press ctrl+t", 'type "https://evil.org"', "press enter"], goal=goal)
