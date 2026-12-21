"""Assistant targets come entirely from the current desktop or the user's voice."""
from types import SimpleNamespace

import pytest

from utils import screen_windows as win
from utils.freefall.mapping import Mapping, normalize_absolute
from utils.screen_targets import Hit, Query, interpret, matches, ocr_matches
from utils.command_intents import Unavailable

pytestmark = pytest.mark.core_headless


def tab(name, index=0):
    return Hit("window", "tabitem", name, (-880+index*100, 18, 94, 24), str(index))


@pytest.mark.parametrize("text,title", [
    ("Look at my browser window and click on the YouTube tab.", "My playlist - YouTube"),
    ("go to property 24 tab", "Property24 - apartments"),
    ("Click on the Property twenty four tab", "Houses for rent | Property24"),
    ("Switch to the tab called Azure Nebula", "Azure Nebula"),
    ("Could you please select the Moonrocks 37 tab?", "Moonrocks37 - report"),
    ("go to the tab for coffee in my browser", "Coffee - local news"),
    ("click the You Tube tab", "(1) YouTube"),
    ("Click the portal tab", "Portal")])
def test_dynamic_target(text, title):
    rows = [tab("Unknown"), tab(title, 1), tab("Even more", 2)]
    assert matches(interpret(text), rows) == [rows[1]]


@pytest.mark.parametrize("text", ["Don't click Sign in", "click A then click B", "No do not click it",
                                  "click this", "click A and open B", "example click send", "cancel"])
def test_no_accidental_actions(text):
    assert interpret(text) is None


def test_ambiguous_and_unrelated_matches():
    q = interpret("Click on the report tab")
    hits = [tab("Report 1"), tab("Report 2", 1)]
    assert matches(q, hits + [tab("reporter", 2)]) == hits
    assert not matches(interpret("click Settings"), [Hit(1,"button","Reset settings",(1,2,3,4),"b")])
    assert matches(interpret("click Café"), [Hit(1,"button","CAFÉ",(1,2,3,4),"b")])
    assert Hit(1, "button", "Send", (1,2,3,4),"b").needs_review
    assert not tab("Any unrelated tab").needs_review


def test_ocr_coordinates_and_virtual_monitor():
    line = [{"text":"A","rect":[10,20,8,12]}, {"text":"North","rect":[30,20,42,12]},
            {"text":"Wind","rect":[74,19,30,14]}]
    result = ocr_matches(1, interpret("Click North Wind"), [line], (-1920,40))
    assert result[0].rect == (-1890,59,74,14)
    m = Mapping(960,540,-1920,0,1920,1080)
    assert m.to_global(100,20) == (-1719.,41.)
    assert normalize_absolute(-1920,0,-1920,0,3840,1080) == (0,0)
    assert normalize_absolute(1919,1079,-1920,0,3840,1080) == (65535,65535)


@pytest.mark.parametrize("cause", ["moved","covered","cancel","user"])
def test_never_click_a_stale_target(monkeypatch, cause):
    hit = tab("Example")
    monkeypatch.setattr(win, "protect", lambda w: None)
    monkeypatch.setattr(win, "glide", lambda pos,valid: None)
    monkeypatch.setattr(win, "visible", lambda *a: cause != "covered")
    monkeypatch.setattr(win, "unchanged", lambda h: cause != "moved")
    monkeypatch.setattr(win, "cursor", lambda: hit.center)
    monkeypatch.setattr(win, "_free", lambda: cause != "user")
    monkeypatch.setattr(win, "_input", lambda *a: pytest.fail("unexpected click"))
    with pytest.raises(Unavailable):
        win.dispatch(hit, lambda: cause != "cancel", lambda p: None)


def test_vision_box_and_cost_accounting(monkeypatch, tmp_path):
    from utils import screen_vision as vision, command_ai
    ai = command_ai.Decision(command_ai.Usage(tmp_path / "ledger.db"))
    ai.configure("synthetic-test-google-key", 1, False)
    response = dict(usageMetadata=dict(promptTokenCount=800, totalTokenCount=850),
                    candidates=[dict(finishReason="STOP",content=dict(parts=[dict(text='{"box":[50,50,150,250]}')]))])
    monkeypatch.setattr(vision, "_payload", lambda *a: b"fake")
    monkeypatch.setattr(vision, "_generate", lambda *a: response)
    assert vision.visual_box(ai, SimpleNamespace(size=(1000,500)), "symbol", (-1000,0),
                             lambda: True) == (-950,25,200,50)
    assert ai.usage.tokens == 800*3+50*25
    for bad in ("[-1,10,30,100]", "[1,2,3,1001]", "[true,1,2,30]", "[20,10,10,20]"):
        response["candidates"][0]["content"]["parts"][0]["text"] = '{"box":'+bad+'}'
        with pytest.raises(ValueError):
            vision.decode_box(response, (0,0),(1920,1080))


def test_energy_vad_closes_after_pause():
    from utils.freefall.vad import EnergyVAD
    vad = EnergyVAD(rate=44100)
    events = []
    for block in [b"\x00\x00"*1024]*12 + [b"\x00\x20"*1024]*16 + [b"\x00\x00"*1024]*25:
        events.extend(vad.feed(block, emit_speech=False))
    assert [e.kind for e in events] == ["start","end"] and events[1].pcm
