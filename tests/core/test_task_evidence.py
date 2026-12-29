"""Check progress against intended physical window rectangles on a mixed desktop."""
from copy import deepcopy
from dataclasses import replace

import pytest
from PIL import Image

from utils import command_desktop as desktop, task_desktop as desk, task_evidence as evidence

pytestmark = pytest.mark.core_headless
FIRST = desktop.Target(41, 17, 71, "Writer")
OTHER = (22, 65)
LEFT = (-900, -80, -440, 230)
RIGHT = (42, 0, 516, 356)


def pair():
    surface = Image.new("RGB", (1550, 550), "white")
    bounds = (-960, -100, 590, 450)
    prompt = {"app": "Writer", "controls": [], "image_size": [600, 320],
              "open_windows": [{"app": "Writer", "title": "Draft", "active": True, "screen": 1},
                               {"app": "Player", "title": "Balance 842.95", "active": False, "screen": 2}]}
    view = desk.View(FIRST, bounds, None, {}, prompt, surface.resize((600,320)), (), scope="desktop",
                     raw_bounds=bounds, raw_image=surface, target_bounds=LEFT, window_bounds={OTHER: RIGHT})
    return view, replace(view, raw_image=surface.copy(), prompt=deepcopy(prompt))


def test_window_motion_uses_physical_coordinates_and_real_target_even_when_zoomed():
    a, b = pair()
    b.scope, b.bounds = "zoom", RIGHT
    b.raw_image.paste("black", (1010, 113, 1380, 402))
    assert evidence.compare(a, b) == (False, 0.)
    changed, fraction = evidence.compare(a, b, owner=OTHER)
    assert changed and .5 < fraction < .9
    assert evidence.compare(a, b, owner=(OTHER[0], 909)) == (False, None)
    b.raw_image.paste("black", (80, 30, 208, 100))
    assert evidence.compare(a, b)[0]


def test_different_view_shape_or_missing_image_never_counts_as_desktop_progress():
    a, b = pair()
    b.raw_bounds = (0, 0, 1550, 550)
    assert evidence.compare(a, b) == (False, None)
    b.raw_image = None
    b.raw_bounds = a.raw_bounds
    assert evidence.compare(a, b) == (False, None)
    b.prompt["controls"] = [{"role": "checkbox", "label": "New"}]
    assert evidence.compare(a, b) == (True, None)
    assert evidence.compare(a, b, owner=OTHER) == (False, None)


@pytest.mark.parametrize("claim, valid", [
    ("Video is now playing in fullscreen", True), ("Video fills screen 1", True),
    ("Maximized", False), ("Video fills display 2", False), ("Left fullscreen", False),
    ("Fullscreen plus 3 documents", False), ("Fullscreen invoice approved", False),
    ("Fullscreen and sent", False), ("Saved 8374", False),
])
def test_native_window_state_cannot_establish_an_unrelated_claim(claim, valid):
    _, b = pair()
    b.prompt["open_windows"][0]["fullscreen"] = True
    assert evidence.simple_window_claim(b, claim) is valid


def test_corroboration_ocr_uses_only_the_relevant_crop(monkeypatch):
    a, b = pair()
    frames = []
    def read(image):
        frames.append(image.size)
        return [[{"text": "Balance 842.95" if image.size == (474, 356) else "Current record"}]]
    monkeypatch.setattr(desk.screen_vision, "read_text", read)
    assert not a.corroborates("Balance 842.95", focused=True)
    assert frames == [(460, 310)]
    assert b.corroborates("Balance 842.95", focused=True, owner=OTHER)
    assert frames[-1] == (474, 356)
    assert not b.corroborates("Draft", focused=True, owner=OTHER)


def test_two_tiny_indicators_do_not_reset_the_repeat_guard_on_a_large_window():
    a, b = pair()
    a.target_bounds = b.target_bounds = a.raw_bounds
    b.raw_image.paste("black", (27, 34, 32, 39))
    b.raw_image.paste("black", (1508, 510, 1513, 515))
    assert not evidence.compare(a, b)[0]
