"""No-display acceptance of persistent dictation state and mute affordances."""
from __future__ import annotations

import pytest

from utils.ui_state import dictation_error_notice, dictation_presentation


pytestmark = pytest.mark.core_headless


@pytest.mark.parametrize("mode,label", [("hands_free", "HANDS-FREE"), ("live", "LIVE")])
def test_persistent_modes_are_named_and_have_stop_and_mute_hints(mode, label):
    view = dictation_presentation({"mode": mode, "active": True})
    assert view.headline == f"{label} · LISTENING"
    assert "Left Ctrl: mute" in view.hint
    assert "Right Ctrl: finish" in view.hint
    assert not view.freeze_waveform


def test_manual_mute_takes_precedence_over_editing_and_network_activity():
    view = dictation_presentation({
        "mode": "live", "active": True, "muted": True, "editing": True,
        "stage": "transcribing", "queued_count": 2, "pending_count": 1,
    })
    assert view.headline == "LIVE · MUTED"
    assert "No new audio retained or sent" in view.detail
    assert "1 result(s) held safely" in view.detail
    assert "2 queued" in view.detail
    assert "resume" in view.hint
    assert view.freeze_waveform


def test_editing_has_a_distinct_frozen_indicator():
    view = dictation_presentation({"mode": "live", "active": True, "editing": True})
    assert view.headline == "LIVE · PAUSED FOR EDITING"
    assert "keyboard takes priority" in view.detail
    assert view.freeze_waveform
    assert not view.muted


def test_inactive_pending_results_are_not_presented_as_listening():
    view = dictation_presentation({"mode": "live", "active": False, "pending_count": 2})
    assert view.headline == "TEXT WAITING"
    assert "nothing is auto-inserted" in view.detail
    assert view.hint == "Copy pending · Discard pending"
    assert view.freeze_waveform


def test_remapped_key_labels_follow_the_snapshot():
    view = dictation_presentation({"mode": "hands_free", "active": True, "muted": True,
                                   "primary_label": "F8", "secondary_label": "F9"})
    assert view.hint == "F9: resume · F8: finish"


def test_presentation_does_not_leak_arbitrary_runtime_strings():
    view = dictation_presentation({"mode": "live", "active": True,
        "primary_label": "secret primary", "secondary_label": "secret secondary",
        "stage": "secret stage", "error": "secret error", "transcript": "secret transcript",
        "queued_count": -10, "pending_count": "secret count"})
    assert "secret" not in repr(view)
    assert view.pending_count == view.queued_count == 0


def test_finished_session_is_not_still_marked_muted():
    view = dictation_presentation({"active": False, "muted": True, "editing": True})
    assert view.headline == "READY"
    assert not view.muted and not view.editing


def test_remapped_hold_mode_shows_release_not_mute():
    view = dictation_presentation({"mode": "hold", "active": True, "primary_label": "F8"})
    assert view.hint == "Release F8 to transcribe"
    assert "mute" not in view.hint


def test_partial_insertion_warning_precedes_counts_and_survives_mute_state():
    view = dictation_presentation({
        "mode": "live", "active": True, "muted": True, "pending_count": 1,
        "error": "Insertion interrupted; some text may already exist. Inspect before copying pending text.",
    })
    assert view.headline == "LIVE · MUTED"
    assert view.detail.startswith("Partial insertion: inspect existing text before copying pending text.")
    assert view.notice == "Partial insertion: inspect existing text before copying pending text."
    assert view.freeze_waveform


@pytest.mark.parametrize("raw,expected", [
    ("Target changed. Focus the intended field, then explicitly unmute.", "Target changed:"),
    ("Backlog paused capture. Earlier audio will finish into held text; copy/discard it before resuming.", "Backlog paused capture:"),
    ("Transcription failed; session paused. No automatic retry was made.", "Transcription failed:"),
    ("Microphone has not closed. Recording stays blocked until its owner exits.", "Microphone is still closing:"),
    ("Pending text exceeded its memory limit and was truncated. Finish this session.", "Pending text was truncated"),
])
def test_runtime_reasons_use_fixed_clear_copy(raw, expected):
    assert dictation_error_notice(raw).startswith(expected)


@pytest.mark.parametrize("value", ["RuntimeError: bearer=secret transcript=private", {"private": "payload"}, 123])
def test_unknown_runtime_errors_are_generic_not_echoed(value):
    notice = dictation_error_notice(value)
    assert notice == "Attention required: inspect this session before continuing."


@pytest.mark.parametrize("status", [{"processing": True}, {"stage": "transcribing"}])
def test_live_processing_keeps_listening_visible_with_processing_subtitle(status):
    view = dictation_presentation({"mode": "live", "active": True, **status})
    assert view.headline == "LIVE · LISTENING"
    assert view.detail == "Processing phrase · microphone is still listening"
    assert not view.freeze_waveform


def test_live_processing_does_not_override_editing_pause():
    view = dictation_presentation({"mode": "live", "active": True,
                                   "processing": True, "editing": True})
    assert view.headline == "LIVE · PAUSED FOR EDITING"
    assert "microphone is still listening" not in view.detail
    assert view.freeze_waveform


def test_finished_capture_processing_never_claims_mic_is_listening():
    view = dictation_presentation({"mode": "live", "active": True,
                                   "processing": True, "finishing": True})
    assert view.headline == "LIVE · FINISHING"
    assert "Listening stopped" in view.hint
    assert "microphone is still listening" not in view.detail
    assert view.freeze_waveform
