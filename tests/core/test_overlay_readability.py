"""Regression checks for the Midnight Signal capsule's instrument lane."""
from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from utils import midnight_overlay as ui
from utils import transcription_backend
from utils.ui_state import dictation_presentation


pytestmark = pytest.mark.core_headless


@pytest.fixture
def renderer(monkeypatch):
    monkeypatch.setattr(ui.tk, "ROUND", "round", raising=False)
    monkeypatch.setattr(ui.tk, "ARC", "arc", raising=False)
    overlay = object.__new__(ui.MidnightSignalOverlay)
    overlay._draw_microphone = lambda *_args: None
    overlay.waveform_provider = lambda: ()
    overlay.reduced_motion = True
    return overlay


@pytest.mark.parametrize("mode", ["live", "hands_free"])
@pytest.mark.parametrize("width,paused,show_level", [
    (548, {}, True), (360, {}, False), (548, {"muted": True}, False),
    (548, {"editing": True}, False), (548, {"finishing": True}, False),
])
def test_level_lane_only_when_listening_and_space_allows(renderer, monkeypatch, mode, width, paused, show_level):
    formatter = MagicMock(return_value="70 / 100")
    monkeypatch.setattr(ui, "microphone_level_label", formatter)
    state = SimpleNamespace(elapsed_label="12s", level_dbfs=-18.0, level_fraction=0.7)
    canvas = MagicMock()
    renderer._draw_dictation_session(canvas, width, 88, state, dictation_presentation({
        "mode": mode, "active": True, **paused,
    }))
    if show_level:
        formatter.assert_called_once_with(state.level_dbfs)
    else:
        formatter.assert_not_called()
    lines = {call.kwargs.get("tags"): call.args for call in canvas.create_line.call_args_list}
    assert (("input-level-track",) in lines) is show_level
    if show_level:
        left, _, right, _ = lines[("input-level-track",)]
        assert lines[("input-level-fill",)][2] == pytest.approx(left + (right - left) * 0.7)


@pytest.mark.parametrize("stage,caption", [
    ("Preparing audio", "Lossless compression"), ("Uploading", "Sending to gateway"),
    ("Retry queued", "Focus destination now"), ("Inserting text", "Keep the target focused"),
])
def test_processing_stages_show_action_instead_of_unconfirmed_route(renderer, stage, caption):
    renderer._processing_strategy_label = MagicMock(side_effect=AssertionError("Not a routing stage"))
    canvas = MagicMock()
    renderer._draw_processing(canvas, 548, 88, SimpleNamespace(headline=stage, elapsed_label="3s"))
    copy = {call.kwargs["text"] for call in canvas.create_text.call_args_list}
    assert {stage.upper(), caption} <= copy


def test_orbit_glow_meets_the_tip_of_the_tk_arc_in_reduced_motion(renderer):
    renderer._processing_strategy_label = lambda _state: "Gateway default"
    canvas = MagicMock()
    renderer._draw_processing(canvas, 548, 88, SimpleNamespace(headline="Transcribing", elapsed_label="3s"))
    arc = canvas.create_arc.call_args_list[0]
    x1, y1, x2, y2 = arc.args
    theta = math.radians(arc.kwargs["start"] + arc.kwargs["extent"])
    glow = next(call for call in canvas.create_oval.call_args_list
                if call.kwargs.get("tags") == ("processing-comet",))
    a, b, c, d = glow.args
    assert (a + c) / 2 == pytest.approx((x1 + x2) / 2 + math.cos(theta) * (x2 - x1) / 2)
    assert (b + d) / 2 == pytest.approx((y1 + y2) / 2 - math.sin(theta) * (y2 - y1) / 2)


def test_bundled_transcription_does_not_advertise_gateway_routing(renderer, monkeypatch):
    monkeypatch.setattr(transcription_backend, "get_runtime_backend_config",
                        lambda: SimpleNamespace(backend="bundled", provider_strategy="openai-only"))
    assert renderer._processing_strategy_label(None) == "Bundled backend"


def test_wrap_width_scales_with_coordinates_and_caches_glyph_measurements(renderer):
    canvas = MagicMock()
    # Emulate a substituted wide font: Tk measures in physical pixels, while
    # the caller supplies a logical lane. Clipping must not make a second row.
    canvas.tk.call.side_effect = lambda *args: len(args[-1]) * 12
    renderer._render_scale = 2
    for _ in range(2):
        renderer._text(canvas, 50, 30, "Sample text", width=36)
        options = canvas.create_text.call_args.kwargs
        assert options["width"] == 72
        assert options["text"] == "Sampl…"
        if canvas.create_text.call_count == 1:
            measured = canvas.tk.call.call_count
    assert canvas.tk.call.call_count == measured
