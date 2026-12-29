"""Compare the window an action reached, separately from the desktop shown to the model."""
from __future__ import annotations

import re

from utils.freefall.gate import thumbnail

_WINDOW_STATE = re.compile(r"\b(full[\s-]?screen|fills? (?:the )?(?:entire )?(?:display|screen|monitor)|maximi[sz]ed)\b", re.I)
_DISPLAY = re.compile(r"\b(?:screen|monitor|display)\s*#?(\d+)\b", re.I)
_EXIT = re.compile(r"\b(?:exit(?:ed)?|left|not|no longer|out of|restored|off)\b", re.I)


def identity(target):
    return (target.hwnd, target.pid) if target else None


def active(view):
    return next((r for r in view.prompt.get("open_windows", ())
                 if isinstance(r, dict) and r.get("active") and not r.get("minimized")), {})


def window_claim(view, text):
    """True/False for an explicit native window state. No verdict for other claims."""
    match = _WINDOW_STATE.search(text)
    if not match:
        return None
    row = active(view)
    state = "maximized" if match.group(1).casefold().startswith("maximi") else "fullscreen"
    screen = str(row.get("screen", ""))
    if any(number != screen for number in _DISPLAY.findall(text)):
        return False
    if state not in row and "active_window_state" not in view.prompt:
        return False
    present = bool(row.get(state)) or view.prompt.get("active_window_state") == state
    return present != bool(_EXIT.search(text))


def simple_window_claim(view, text):
    """Never let a window transition vouch for a number, code or second claim."""
    if window_claim(view, text) is not True:
        return False
    # Permit descriptions of the verified state, not unrelated outcomes.
    vocabulary = set("the this a an active is in on of now was has been entered went into mode entire "
                     "app window player video playing fills fill display monitor screen full fullscreen "
                     "maximized maximised restored exit exited left not no longer out off".split())
    vocabulary.update(re.findall(r"[^\W\d_]+", str(active(view).get("app", "")).casefold()))
    rest = _DISPLAY.sub("", text.casefold())
    return not re.search(r"\d", rest) and set(re.findall(r"\w+", rest)).issubset(vocabulary)


def _bounds(view, key):
    if key and key == identity(view.target) and view.target_bounds:
        return view.target_bounds
    return (view.window_bounds or {}).get(key)


def _sample(view, rect):
    image = view.raw_image
    if image is None or not rect or len(view.raw_bounds) != 4:
        return None
    x, y, _, _ = view.raw_bounds
    left, top, right, bottom = rect
    crop = max(0, left-x), max(0, top-y), min(image.width, right-x), min(image.height, bottom-y)
    if crop[2] - crop[0] < 4 or crop[3] - crop[1] < 4:
        return None
    # Reduce inside the native bounds directly. This avoids copying two
    # large bitmaps when the user is working in a maximized window.
    factor = min((crop[2] - crop[0]) // 192, (crop[3] - crop[1]) // 120)
    return thumbnail(image.reduce(factor, box=crop) if factor >= 2 else image.crop(crop))


def compare(before, after, *, owner=None):
    """Return progress and the fraction of changed samples inside the intended window.

    A bounding rectangle around two blinking pixels can span both monitors.
    Use actual sample counts, physical window bounds and the already masked
    native frames. Never compare a zoomed crop with a different-sized overview.
    """
    if before.scope not in ("desktop", "zoom"):
        return before.comparison(after)
    source, dest = identity(before.target), identity(after.target)
    key = owner or source
    if dest is not None and source != dest:
        return True, None
    foreground = key is not None and key == source == dest
    controls = foreground and before.prompt.get("controls") != after.prompt.get("controls")
    old, new = _bounds(before, key), _bounds(after, key)
    if not old or not new or before.raw_bounds != after.raw_bounds:
        return controls, None
    if tuple(old) != tuple(new):
        return True, None
    a, b = _sample(before, old), _sample(after, new)
    if a is None or b is None:
        return controls, None
    from PIL import ImageChops

    counts = ImageChops.difference(a, b).histogram()
    fraction = sum(counts[17:]) / (a.width * a.height)
    # A caret or a pair of isolated status lights is not progress. Native
    # control changes still count even when they affect less than one sample.
    return controls or fraction > .0015, fraction
