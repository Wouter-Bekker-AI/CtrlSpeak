from __future__ import annotations

import ast
import inspect
import pytest
from utils.keyboard_guide import KEY_LABELS, build_lesson, guide_self_test
from utils.dictation_modes import DictationMode, DictationGestures, GestureAction, SUPPORTED_GESTURE_KEYS

pytestmark = pytest.mark.core_headless


@pytest.mark.parametrize("keys",[("bad","ctrl_l"),("f8","f8"),("ctrl_r","bad"),("f9","f10")])
def test_saved_key_fallback_matches_runtime(keys):
    from utils.keyboard_guide import effective_keys
    try:
        gestures=DictationGestures(primary_key=keys[0],secondary_key=keys[1])
    except ValueError:
        gestures=DictationGestures()
    assert effective_keys(*keys)==(gestures.primary_key,gestures.secondary_key)


@pytest.mark.parametrize("mode", [m.value for m in DictationMode])
@pytest.mark.parametrize("keys", [(a,b) for a in SUPPORTED_GESTURE_KEYS for b in SUPPORTED_GESTURE_KEYS if a!=b])
def test_lesson_describes_actual_configured_keys_and_all_states(mode, keys):
    lesson = build_lesson(mode,*keys)
    assert KEY_LABELS[keys[0]] in lesson.shortcut
    assert all(step.duration_ms > 0 and step.keys_down <= set(keys) for step in lesson.steps)
    assert lesson.steps[0].state == "ready" and lesson.steps[-1].state == "done"
    if mode != "hold":
        assert KEY_LABELS[keys[1]] in lesson.shortcut
        assert {"muted","recording","processing","done"} <= {s.state for s in lesson.steps}
    assert "Ctrl+C/V" in lesson.safety or mode == "hold"


@pytest.mark.parametrize("keys", [("bad","ctrl_l"),("ctrl_r","ctrl_r"),("ctrl_r","bad")])
def test_rejects_invalid_or_duplicate_keys(keys):
    with pytest.raises(ValueError):build_lesson("hold",*keys)


@pytest.mark.parametrize("windows,enabled,expected", [(False,True,"requires Windows"),
    (True,False,"Live is off"),(True,True,"Live is enabled")])
def test_live_availability_is_truthful(windows,enabled,expected):
    lesson = build_lesson("live",windows=windows,live_enabled=enabled)
    assert expected in lesson.availability
    assert "release both" in lesson.shortcut
    assert any("after both" in s.detail for s in lesson.steps)


def test_demo_tap_durations_match_real_gesture_recognizer():
    lesson=build_lesson("hands_free")
    g=DictationGestures()
    clock=0.0
    actions=[]
    down=set()
    mode=None
    for step in lesson.steps:
        for key in down-step.keys_down:actions.extend(g.release(key,mode=mode,now=clock))
        for key in step.keys_down-down:actions.extend(g.press(key,mode=mode,now=clock))
        if GestureAction.START_HANDS_FREE in actions:mode=DictationMode.HANDS_FREE
        clock+=step.duration_ms/1000
        down=set(step.keys_down)
    assert GestureAction.START_HANDS_FREE in actions
    assert actions.count(GestureAction.TOGGLE_MUTE)==2
    assert GestureAction.FINISH in actions
    assert GestureAction.START_HOLD not in actions


def test_guide_content_is_independent_of_recording_input_and_network():
    from utils import keyboard_guide
    forbidden = {"utils.system", "utils.dictation_integration", "requests", "pynput",
                 "pyautogui", "pyaudio", "subprocess", "ctypes"}
    tree = ast.parse(inspect.getsource(keyboard_guide))
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imports.update(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
    assert not imports & forbidden
    assert guide_self_test() == {"ok": True, "modes": 3, "simulation_only": True}
