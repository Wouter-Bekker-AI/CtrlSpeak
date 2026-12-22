"""0.8.1 regressions: no microphone, global hook, input injection or visible UI."""
from pathlib import Path
import subprocess
import sys

import pytest

from utils.hotkeys import key_name, is_right_control

pytestmark = pytest.mark.core_headless


@pytest.mark.parametrize("name", ["ctrl", "Key.ctrl", "ctrl_l", "Key.ctrl_l"])
def test_generic_and_explicit_left_control_have_one_gesture_identity(name):
    assert key_name(name) == "ctrl_l"
    assert not is_right_control(name)


def test_native_windows_pynput_control_objects_without_starting_a_listener():
    if not sys.platform.startswith("win"):
        pytest.skip("Windows backend enumeration, without hooks")
    script = """
from pynput.keyboard import Key
from utils.hotkeys import key_name
from utils.dictation_modes import DictationGestures, GestureAction
assert key_name(Key.ctrl) == key_name(Key.ctrl_l) == 'ctrl_l'
assert key_name(Key.ctrl_r) == 'ctrl_r'
for left in (Key.ctrl, Key.ctrl_l):
    g = DictationGestures()
    g.press(left, now=0)
    g.press(Key.ctrl_r, now=.1)
    assert g.release(Key.ctrl_r, now=.2) == ()
    assert g.release(left, now=.3) == (GestureAction.START_LIVE,)
"""
    result = subprocess.run([sys.executable, "-c", script],
                            cwd=Path(__file__).resolve().parents[2],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
