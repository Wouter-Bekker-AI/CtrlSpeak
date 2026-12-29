"""Content-free desktop timings and report boundaries."""
import json

import pytest

from utils.task_trace import RunTrace

pytestmark = pytest.mark.core_headless


def test_trace_freezes_cancelled_waits_and_does_not_record_untrusted_text():
    clock = [10.]
    private = "untrusted app or personal data"
    trace = RunTrace(private, private, spoken=True, clock=lambda: clock[0])
    with trace.track("observe"):
        clock[0] += .215
    with trace.track("plan"):
        clock[0] += .76
    trace.action("el_press")
    trace.action("type")
    trace.action(private)
    trace.evidence(private)
    trace.batch(interrupted=True)
    with trace.track("review"):
        clock[0] += 3.100
        cancelled = trace.report(total_ms=4075, result=private, recoveries=1)
        clock[0] += 48.
    assert private not in cancelled
    report = json.loads(cancelled)
    assert report["engine"] == "unknown" and report["mode"] == "run"
    assert report["result"] == "stopped" and report["input"] == "voice"
    assert (report["planMs"], report["observeMs"], report["reviewMs"]) == (760, 215, 3100)
    assert report["turns"] == report["replans"] == report["observations"] == report["reviews"] == 1
    assert report["batches"] == report["interruptedBatches"] == 1
    assert report["actions"] == ["click", "type"]
    assert report["evidence"] == "none"


def test_trace_bounds_counters_and_never_uses_exception_messages_as_fields():
    trace = RunTrace("openai", "ask")
    with pytest.raises(ValueError), trace.track("private string"):
        pytest.fail("An unknown phase should not be logged")
    with pytest.raises(ValueError), trace.track("plan"):
        raise ValueError("sensitive provider error")
    for _ in range(500):
        trace.action("press")
    trace.evidence("visual")
    report = trace.snapshot(result="cancelled", total_ms=-1)
    assert len(report["actions"]) == 180
    assert report["turns"] == 1 and report["totalMs"] == 0
    assert report["evidence"] == "visual"
    assert "sensitive" not in str(report)
