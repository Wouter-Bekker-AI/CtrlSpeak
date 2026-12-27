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
    dx, dy = normalize_absolute(1919,1079,-1920,0,3840,1080)
    assert (dx * 3840) // 65536 - 1920 == 1919
    assert (dy * 1080) // 65536 == 1079
    # Verify exact zero-pixel inverse across 4480x1440 dual-monitor virtual screen (Display 1 + Display 2)
    for px in (0, 10, 1280, 2559, 2560, 3000, 3875, 4479):
        for py in (0, 10, 540, 878, 1079, 1439):
            ax, ay = normalize_absolute(px, py, 0, 0, 4480, 1440)
            assert (ax * 4480) // 65536 == px
            assert (ay * 1440) // 65536 == py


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


def test_ancestry_and_control_state_survive_uia_snapshot():
    from utils.screen_targets import from_rows, suggestions
    rows = from_rows("w", [dict(name="  Edi\u200bt ", role="button", rect=[0, y, 20, 20],
                                id=str(y), parent=p, state=False, method="toggle")
                           for y, p in enumerate(["Preferences / Billing", "Preferences / Shipping"])])
    assert matches(interpret("Click Edit under Shipping"), rows) == [rows[1]]
    assert not matches(interpret("Click Edit under Ship"), rows)
    assert not rows[1].state and rows[1].method == "toggle" and "Shipping" in rows[1].caption
    hit = Hit("w", "button", "Preferences", (20, 20, 40, 20), "c")
    close, = suggestions(interpret("Click Preferances"), [hit])
    assert close.needs_review and not suggestions(interpret("Click Preferances under File"), [hit])
    assert not suggestions(interpret("Click Preferances checkbox"), [hit])


def test_badge_layout_and_speech_preserve_other_commands():
    from utils.opensky import numbers
    assert numbers.command("three", True) == 3
    assert numbers.command("three", False) is None
    assert numbers.command("Click twenty-one", True) == 21
    assert numbers.command("Click number forty eight", False) == 48
    assert numbers.command("click number 49", True) == 0
    assert numbers.command("click 3", False) is None
    assert numbers.command("click Edit", True) is None
    rows = [Hit("w", "button", "Test", (-1900+i%10*170, 60+i//10*110, 70, 34), str(i)) for i in range(60)]
    layout = numbers.layout(rows + rows, (-1920, 0, 0, 960), 1.5)
    assert len(layout) == 48 and len({h.identity for h, _, _ in layout}) == 48
    assert all(-1920 < x < 0 and 0 < y < 960 for _, x, y in layout)


def test_unchanged_and_verified_state_need_matching_identity(monkeypatch):
    from dataclasses import replace
    item = Hit("w", "checkbox", "Digest", (1, 1, 20, 20), "1", state=False, method="toggle")
    monkeypatch.setattr(win.time, "sleep", lambda delay: None)
    monkeypatch.setattr(win, "elements", lambda *_: [replace(item, state=True)])
    assert not win.unchanged(item)
    assert win._outcome(item, True) == "Verified · On"
    monkeypatch.setattr(win, "elements", lambda *_: [replace(item, identity="2", state=True)])
    assert "Verified" not in win._outcome(item, True)


def test_no_second_click_after_native_timeout(monkeypatch):
    item = Hit(SimpleNamespace(hwnd=1), "button", "Home", (1, 1, 20, 20), "1", method="invoke")
    monkeypatch.setattr(win, "protect", lambda *_: None)
    monkeypatch.setattr(win, "glide", lambda *_: None)
    for key in ("visible", "unchanged", "_free"):
        monkeypatch.setattr(win, key, lambda *_: True)
    monkeypatch.setattr(win, "cursor", lambda: item.center)
    monkeypatch.setattr(win, "ctypes", SimpleNamespace(windll=SimpleNamespace(user32=SimpleNamespace(
        GetForegroundWindow=lambda: 1))))
    monkeypatch.setattr(win, "_input", lambda *_: pytest.fail("duplicate click"))
    def fail(*args):
        raise Unavailable("uncertain")
    monkeypatch.setattr(win, "_activate", fail)
    with pytest.raises(Unavailable, match="uncertain"):
        win.dispatch(item, lambda: True, lambda p: None)


def test_context_at_multiple_resolutions_and_negative_monitor_origin():
    from utils.screen_context import context_match
    from utils.screen_targets import from_rows
    rows = from_rows("w", [
        dict(name="Country", role="text", rect=[-945, 320, 90, 24], id="label", owner="group"),
        dict(name="", role="combobox", rect=[-830, 320, 160, 24], id="near", owner="group", sibling=2),
        dict(name="", role="combobox", rect=[-830, 370, 160, 24], id="far", owner="group"),
        dict(name="", role="button", rect=[-590, 250, 24, 24], id="gear", help="Settings", actions=["invoke"]),
        dict(name="", role="button", rect=[-150, 240, 24, 24], id="zoom", automation="ZoomIn"),
        dict(name="Close", role="button", rect=[-30, 1, 24, 24], id="x"),
        dict(name="Close", role="button", rect=[-250, 420, 24, 24], id="x2")])
    def pick(text):
        hit, = context_match(interpret(text), rows, (-1000, 0, 0, 540))
        return hit
    assert pick("Click the dropdown next to Country").identity == "near"
    assert pick("Click the gear icon").actions == ("invoke",)
    assert pick("Click Zoom In").identity == "zoom"
    assert pick("Click the X in the top right").identity == "x"
    assert rows[1].anonymous and rows[1].sibling == 2


def test_ordinal_result_and_button_with_overlapping_dialog():
    from utils.screen_context import context_match
    from dataclasses import replace
    options = [Hit(1, "listitem", name, (30, n*30, 100, 30), name, parent="Search results")
               for n, name in enumerate(["North", "West", "South"])]
    assert context_match(interpret("Click the second result"), options[::-1]) == [options[1]]
    assert not context_match(interpret("Click the fourth result"), options)
    buttons = [replace(h, role="button") for h in options]
    assert context_match(interpret("Click the last button"), buttons) == [buttons[-1]]
    raised = replace(buttons[0], layer="dialog", identity="modal")
    assert context_match(interpret("Click North"), buttons + [raised]) == [raised]
    wrong = replace(buttons[0], name="Reset settings")
    assert not context_match(interpret("Click Settings"), [wrong])


def test_dense_layout_makes_every_control_reachable():
    from utils.opensky import numbers
    rows = [Hit("w", "button", "Test", (20+i%10, 30+i//10, 20, 20), str(i)) for i in range(57)]
    pages = numbers.layout(rows, (0, 0, 300, 200), all_pages=True)
    assert len(pages) > 1 and all(0 < len(p) <= 48 for p in pages)
    assert sorted(int(h.identity) for page in pages for h, _, _ in page) == list(range(len(rows)))
    assert numbers.command("next page", True) == "next"
    assert numbers.command("previous numbers", True) == "previous"
    assert numbers.command("next page", False) is None


def test_windows_delayed_pointer_motion_distinguishes_manual_interruption(monkeypatch):
    positions = iter([(50, 70), (50, 70), (62, 100), (76, 117)])
    monkeypatch.setattr(win, "cursor", lambda: next(positions))
    monkeypatch.setattr(win.time, "sleep", lambda _: None)
    win._wait_for_motion((50, 70), (62, 100), lambda: True)
    with pytest.raises(Unavailable, match="Pointer moved"):
        win._wait_for_motion((62, 100), (80, 120), lambda: True)


def test_screen_history_uses_existing_tab_snapshot_within_one_group():
    from utils.screen_targets import from_rows
    tabs = from_rows("w", [dict(role="tabitem", selected=active, name=name, owner=owner, id=name,
                               rect=[10, 10, 22, 22]) for name, owner, active in
                           [("Home", "left", True), ("Report", "left", False), ("Notes", "right", True)]])
    assert tabs[1].previous_tab == tabs[0] and tabs[0].previous_tab is None


def test_rescan_after_navigation_precedes_model_call(monkeypatch):
    fresh = Hit("w", "button", "Open reports", (20, 15, 90, 20), "updated")
    snapshots = iter([[], [fresh]])
    monkeypatch.setattr(win, "elements", lambda *args: next(snapshots))
    monkeypatch.setattr(win, "visible", lambda *args: True)
    monkeypatch.setattr(win.time, "sleep", lambda _: None)
    assert win.locate("w", interpret("Click Open reports"), lambda: True, scoped=True,
                      decide=lambda _: pytest.fail("No need for a model")) == [fresh]
