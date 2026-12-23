"""Exercise multi-turn Freefall actions with isolated model and Windows adapters."""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from utils import command_ai, command_desktop as desktop, desktop_tasks as tasks
from utils import task_desktop as desk, task_model, screen_windows as win
from utils.command_intents import Unavailable
from utils.freefall.commands import parse_line
from utils.screen_targets import Hit
from utils.voice_commands import Commands

pytestmark = pytest.mark.core_headless
TARGET = desktop.Target(123, 45, 67, "Chrome")
GOAL = "Open Chrome, navigate to Property24 and search for houses in Pretoria"


def answer(line, review=False):
    return dict(action=line, expect="Inspect results", review=review)


def screen(n, *labels, image=None, target=TARGET):
    rows = [Hit(target, "edit" if title == "Search" else "button", title,
                (-930, 30+i*30, 90, 22), str(i), raw_name=title) for i, title in enumerate(labels)]
    bounds = (-1000, 10, 0, 810)
    table, hits, items = desk.table_for(n, bounds, rows, GOAL)
    prompt = dict(app=target.app, controls=items)
    if image:
        prompt["image_size"] = list(image.size)
    return desk.View(target, bounds, table, hits, prompt, image, ())


@pytest.fixture
def rig(monkeypatch, tmp_path):
    app = SimpleNamespace(settings={}, client_enabled=True, _transcription_state_lock=threading.RLock(),
                          is_transcription_busy=lambda: False)
    live = SimpleNamespace(target=TARGET, actions=[], observations=[], replies=[], screens=[])
    cmd = live.cmd = Commands(app, SimpleNamespace(foreground=lambda: live.target))
    cmd.decision = command_ai.Decision(command_ai.Usage(tmp_path/"usage.sqlite"))
    cmd.configure(True, True, True, "f8")
    cmd.set_decision("synthetic-key-for-tasks", 1, False)
    cmd.assistant.enabled = cmd.assistant.tasks = True

    def observe(sequence, target, goal, share_image, valid, **options):
        assert valid() and not share_image and target == live.target
        value = live.screens.pop(0)
        live.observations.append(value)
        return value

    def model(key, data):
        assert key == "synthetic-key-for-tasks"
        content = json.loads(data)["contents"][0]["parts"]
        assert len(content) == 1
        context = json.loads(content[0]["text"])
        assert context["current_screen"] == live.observations[-1].prompt
        assert len(context["previous_steps"]) == len(live.observations)-1
        return {"usageMetadata": {"promptTokenCount": 128, "totalTokenCount": 158},
                "candidates": [{"finishReason": "STOP", "content": {"parts": [
                    {"text": json.dumps(answer(live.replies.pop(0)))}]}}]}

    def dispatch(hit, valid, arrived, gesture):
        assert valid()
        arrived(hit.center)
        live.actions.append(hit.name)
        return "Click sent"

    def settle(self, cmd, view):
        self.job.changing_window = False
        self.job.delivered = None
        return self.observe()

    monkeypatch.setattr(desk, "observe", observe)
    monkeypatch.setattr(tasks.Runner, "settle", settle)
    monkeypatch.setattr(task_model.screen_vision, "_generate", model)
    monkeypatch.setattr(win, "dispatch", dispatch)
    monkeypatch.setattr(win, "protect", lambda *_: None)
    def run():
        assert cmd.run_text(GOAL)
        cmd.worker.join(3)
        assert not cmd.busy(), cmd.message
    live.run = run
    return live


def test_freefall_real_parser_and_screen_ids():
    snap = screen(5, "Search", "Sort")
    n = next(k for k, h in snap.hits.items() if h.name == "Search")
    cmd = tasks.parse_action(answer(f'type #{n} "a café"'), snap)
    assert cmd.verb == "el_type" and cmd.args["table"] == "5"
    assert cmd.args["text"] == "a café"
    assert cmd.args["element"]["x"] == 70
    assert parse_line("press enter").args == {"keys": ["return"]}
    assert desk.link("property24.com") == "https://property24.com"
    assert desk.link("Outlook") is None
    for dangerous in ("javascript:alert(1)", "file:///etc/passwd", "https://user@example.com", "https://site.test:777"):
        with pytest.raises(Unavailable):
            desk.link(dangerous)


@pytest.mark.parametrize("line", ["click #3", "type #4 test", "press #11", "click #1\nclick #2",
                                   "hold control", "type \"blind input\"", "clipboard read"])
def test_unknown_actions_never_execute(line):
    with pytest.raises(Unavailable):
        tasks.parse_action(answer(line), screen(1, "Search", "Help"))


def test_replans_on_new_tables_opens_site_and_verifies_results(rig, monkeypatch):
    def open_target(view, name, valid, begin):
        assert begin()
        rig.actions.append(name)
        return "Requested navigation"
    def fill(hit, text, valid, arrived):
        assert hit.name == "Search"
        arrived(hit.center)
        rig.actions.append(text)
        return "Text sent"
    monkeypatch.setattr(desk, "open_target", open_target)
    monkeypatch.setattr(desk, "fill", fill)
    monkeypatch.setattr(desk, "focused", lambda target: ("1", "edit"))
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: rig.actions.append(keys))
    rig.screens = [screen(1, "Initial"), screen(2, "Chrome"), screen(3, "Logo", "Search"),
                   screen(4, "Logo", "Search", "Suggestions"), screen(5, "Houses in Pretoria")]
    n = next(k for k, h in rig.screens[2].hits.items() if h.name == "Search")
    rig.replies = ['open "Chrome"', 'open "https://property24.com"', f'type #{n} "houses in Pretoria"',
                   "press enter", 'done "Houses in Pretoria"']
    rig.run()
    assert rig.actions == ["Chrome", "https://property24.com", "houses in Pretoria", (13,)]
    assert len(rig.observations) == 5 and rig.cmd.task_detail == "Houses in Pretoria"
    assert "4 actions" in rig.cmd.message
    assert "Pretoria" not in repr(rig.cmd.snapshot())
    assert rig.cmd.decision.usage.calls == 5
    rig.cmd.cancel()
    assert rig.cmd.task_detail == ""


@pytest.mark.parametrize("stop", ["repeat", "invalid", "unverified"])
def test_no_repeated_or_stale_action_after_ui_change(rig, stop):
    rig.screens = [screen(1, "More"), screen(2, "More")]
    rig.replies = ["click #1", {"repeat":"click #1", "invalid":"click #2", "unverified":'done "Finished"'}[stop]]
    rig.run()
    assert rig.actions == ["More"] and "reports completion" not in rig.cmd.message


def test_focus_change_while_deciding_ends_task_without_input(rig, monkeypatch):
    rig.screens = [screen(1, "More")]
    def reply(*args):
        rig.target = desktop.Target(222, 23, 22, "Other")
        return answer("click #1")
    monkeypatch.setattr(task_model, "next_turn", reply)
    rig.run()
    assert not rig.actions
    assert "stopped" in rig.cmd.message.lower() or "interrupted" in rig.cmd.message.lower()


@pytest.mark.parametrize("decision", ["accept", "cancel"])
def test_review_uses_one_expiring_ticket(rig, decision):
    import time
    c = rig.cmd
    rig.screens = [screen(1, "Send"), screen(2, "Sent")]
    rig.replies = ["click #1", 'done "Sent"']
    assert c.run_text(GOAL)
    end = time.monotonic()+2
    while c.phase != "review" and time.monotonic() < end:
        time.sleep(.01)
    assert not rig.actions and c.phase == "review"
    ticket = c.serial
    assert not c.approve(ticket-1)
    if decision == "accept":
        assert c.approve(ticket)
    else:
        c.cancel()
    assert not c.approve(ticket)
    c.worker.join(2)
    assert not c.busy() and rig.actions == (["Send"] if decision == "accept" else [])


def test_subscription_uses_the_signed_in_cli_and_never_falls_back_to_api(rig, monkeypatch):
    rig.screens = [screen(1, "Start")]
    rig.cmd.planner = "agy"
    monkeypatch.setattr(task_model.cli, "executable", lambda: "agy")
    def run(binary, args, cwd, cancel, timeout, data):
        assert not cancel() and "--json-schema" in args
        profile = Path(cwd, ".agents", "agents", task_model.AGENT+".md").read_text()
        assert "tools: []" in profile and "click #N" in profile
        assert GOAL in json.loads(data)["message"]["content"]
        return b"\n".join(json.dumps(item).encode() for item in [
            {"event": "init", "init": {"agent": task_model.AGENT, "model": task_model.cli.MODEL,
                                        "tools": [], "permission_mode": "request-review"}},
            {"event": "result", "result": {"status": "SUCCESS",
                                            "structured_output": answer('say "Which city?"')}}])
    monkeypatch.setattr(task_model.cli, "_run", run)
    monkeypatch.setattr(task_model.screen_vision, "_generate", lambda *_: pytest.fail("API fallback"))
    rig.run()
    assert rig.cmd.task_detail == "Which city?" and not rig.actions


def test_screen_coordinates_negative_origins_and_visual_change():
    a = screen(1, "Home", image=Image.new("RGB", (500,400), "white"))
    b = screen(2, "Home", image=Image.new("RGB", (500,400), "black"))
    assert a.pixel(4, 7) == (-991, 25) and a.changed(b)
    with pytest.raises(Unavailable):
        screen(3, "Home").pixel(2, 2)
    with pytest.raises(Unavailable):
        a.pixel(500, 400)


def test_unrelated_screen_change_is_not_completion(rig):
    rig.screens = [screen(1, "Search"), screen(2, "Connecting")]
    rig.replies = ["click #1", 'done "Houses in Pretoria"']
    rig.run()
    assert "Could not verify" in rig.cmd.message and not rig.cmd.task_detail


def test_visual_click_checks_pixels_seen_by_the_planner(monkeypatch):
    image = Image.new("RGB", (500, 400), "white")
    view = screen(1, "Home", image=image)
    monkeypatch.setattr(win, "bounds", lambda _: view.bounds)
    current = image.copy()
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda _: current)
    current.paste("black", (50, 50, 90, 90))
    view.check_pixels((200, 200))
    with pytest.raises(Unavailable, match="visual target changed"):
        view.check_pixels((200, 200), (70, 70))


def test_repeated_type_stops_even_when_the_window_is_animating(rig, monkeypatch):
    rig.screens = [screen(1, "Search", "Loading"), screen(2, "Search", "Loaded")]
    rig.replies = ['type #1 "Pretoria"', 'type #1 "Pretoria"']
    def fill(hit, text, valid, arrived):
        rig.actions.append(text)
        return "Text sent"
    monkeypatch.setattr(desk, "fill", fill)
    rig.run()
    assert rig.actions == ["Pretoria"] and "Repeated step" in rig.cmd.message


def test_domain_must_match_spoken_brand_or_be_reviewed():
    def review(address):
        cmd = tasks.parse_action(answer('open "' + address + '"'), screen(1, "Home"))
        return tasks.review_needed(cmd, GOAL, None, None)
    assert not review("https://www.property24.com")
    assert review("https://property.com") and review("https://property24.com.example.org")
    assert review("https://property24.com/private?q=company")


def test_vision_sends_one_frame_only_when_chosen(rig, monkeypatch):
    view = screen(1, "Help", image=Image.new("RGB", (160, 80)))
    calls = []
    def collect(selector, context, frame, valid):
        calls.append(frame)
        return answer('done "Help"')
    monkeypatch.setattr(task_model, "_api", collect)
    for enabled in (False, True):
        rig.cmd.assistant.vision = enabled
        task_model.next_turn(rig.cmd, GOAL, [], view, lambda: True)
    assert calls == [None, view.image]


def test_model_grid_scales_before_mapping_to_the_virtual_desktop():
    view = screen(1, "Home", image=Image.new("RGB", (500, 400)))
    command = tasks.parse_action(answer("drag 0 0 750 250"), view)
    assert command.as_written == "drag 0 0 750 250"
    assert command.args == dict(x1=0, y1=0, x2=375, y2=100)
    assert view.pixel(command.args["x2"], command.args["y2"]) == (-249, 211)
    with pytest.raises(Unavailable):
        tasks.parse_action(answer("click 500 1001"), view)
    with pytest.raises(Unavailable):
        tasks.parse_action(answer("click 500 500"), screen(2, "Home"))
    assert tasks.requested("Go to property24.com")
    assert not tasks.requested("Go to the Property 24 tab")


def test_changed_target_replans_from_new_control_ids_without_replaying(rig, monkeypatch):
    dispatch = win.dispatch
    def move_once(hit, *args):
        if len(rig.observations) == 1:
            raise win.StaleTarget("Layout changed")
        return dispatch(hit, *args)
    monkeypatch.setattr(win, "dispatch", move_once)
    rig.screens = [screen(1, "Next"), screen(2, "Wrong target", "Next"), screen(3, "Results")]
    rig.replies = ["click #1", "click #2", 'done "Results"']
    rig.run()
    assert rig.actions == ["Next"] and len(rig.observations) == 3
    assert rig.cmd.task_detail == "Results"


def test_uncertain_delivery_stops_immediately(rig, monkeypatch):
    def unknown(hit, valid, arrived, gesture):
        arrived(hit.center)
        rig.actions.append(hit.name)
        raise Unavailable("Unconfirmed click")
    monkeypatch.setattr(win, "dispatch", unknown)
    rig.screens = [screen(1, "Next")]
    rig.replies = ["click #1", "click #1"]
    rig.run()
    assert rig.actions == ["Next"] and len(rig.observations) == 1
    assert rig.cmd.message == "Unconfirmed click"


def test_scroll_reaches_requested_panel(rig, monkeypatch):
    def scroll(target, action, valid, arrived, *, point, ticks):
        rig.actions.append((action, point, ticks))
        return "Verified · Scrolled"
    monkeypatch.setattr(win, "scroll", scroll)
    rig.screens = [screen(1, "Menu", image=Image.new("RGB", (500, 400))), screen(2, "More details")]
    rig.replies = ["scroll 750 250 0 -4", 'done "More details"']
    rig.run()
    assert rig.actions == [("scroll down", (-249, 211), 4)]


def test_helium_replans_with_fresh_labels_and_no_api_charges(rig, monkeypatch):
    rig.cmd.planner = "agy"
    rig.screens = [screen(1, "Browse"), screen(2, "Overview", "Details"), screen(3, "Final result")]
    observations = []
    def cli_turn(binary, context, valid):
        assert valid() and binary == "agy"
        data = json.loads(context)
        labels = {r["label"]: r["id"] for r in data["current_screen"]["controls"]}
        assert len(data["previous_steps"]) == len(observations)
        observations.append(labels)
        if "Final result" in labels:
            return answer('done "Final result"')
        return answer("click #" + str(labels.get("Browse") or labels["Details"]))
    monkeypatch.setattr(task_model, "_subscription", cli_turn)
    monkeypatch.setattr(task_model, "_api", lambda *_: pytest.fail("No API fallback"))
    rig.run()
    assert rig.actions == ["Browse", "Details"] and len(observations) == 3
    assert rig.cmd.message == "Helium reports completion · 2 actions"
    assert rig.cmd.decision.usage.calls == 0


@pytest.mark.parametrize("shortcut,expected_vks", [
    ("ctrl+c", (17, 67)),
    ("ctrl+v", (17, 86)),
    ("ctrl+x", (17, 88)),
    ("ctrl+z", (17, 90)),
    ("ctrl+y", (17, 89)),
    ("ctrl+shift+z", (17, 16, 90)),
    ("ctrl+l", (17, 76)),
    ("ctrl+t", (17, 84)),
    ("ctrl+w", (17, 87)),
    ("ctrl+shift+t", (17, 16, 84)),
    ("ctrl+s", (17, 83)),
    ("ctrl+n", (17, 78)),
    ("shift+enter", (16, 13)),
    ("space", (32,)),
    ("backspace", (8,)),
    ("del", (46,)),
    ("f5", (116,)),
    ("alt+left", (18, 37)),
    ("alt+right", (18, 39)),
])
def test_common_windows_shortcuts_parse_and_dispatch(rig, monkeypatch, shortcut, expected_vks):
    monkeypatch.setattr(desk, "focused", lambda target: ("0", "edit"))
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: rig.actions.append(keys))
    rig.screens = [screen(1, "Search"), screen(2, "Copied")]
    rig.replies = [f"press {shortcut}", 'done "Copied"']
    rig.run()
    assert rig.actions == [expected_vks]
    assert rig.cmd.task_detail == "Copied"
