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
    from utils import credential_store
    monkeypatch.setattr(credential_store, "load_openai_api_key", lambda: None)
    monkeypatch.setattr("utils.transcription_backend.get_session_openai_api_key", lambda: None)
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
    monkeypatch.setattr(credential_store, "gemini_free_confirmed", lambda key: key == "synthetic-key-for-tasks")
    monkeypatch.setattr(task_model.task_gemini, "_post_generate",
                        lambda key, selected_model, body, **kw: model(key, body))
    monkeypatch.setattr(win, "dispatch", dispatch)
    monkeypatch.setattr(win, "protect", lambda *_: None)
    def run(goal=GOAL):
        assert cmd.run_text(goal)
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
                                   "hold control", "click 100 200", 'type ""', "clipboard read"])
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
        assert not cancel() and "--disable-slash-commands" in args and "--json-schema" not in args
        profile = Path(cwd, ".agents", "agents", task_model.AGENT+".md").read_text()
        assert "tools: []" in profile and "click #N" in profile and "externally" in profile
        assert GOAL in json.loads(data)["message"]["content"]
        return b"\n".join(json.dumps(item).encode() for item in [
            {"event": "init", "init": {"agent": task_model.AGENT, "model": task_model.cli.MODEL,
                                        "tools": [], "permission_mode": "request-review"}},
            {"event": "result", "result": {"status": "SUCCESS",
                                            "response": json.dumps(answer('say "Which city?"'))}}])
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
    def collect(key, model, context, frame, valid, **kwargs):
        calls.append(frame)
        return answer('done "Help"'), {}
    monkeypatch.setattr(task_model.task_gemini, "next_action", collect)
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
    rig.run({"ctrl+x": "Task cut the selection", "ctrl+v": "Task paste the clipboard"}.get(shortcut, GOAL))
    assert rig.actions == [expected_vks]
    assert rig.cmd.task_detail == "Copied"


def test_openai_responses_planner_schema_store_false_and_no_secret_leak(monkeypatch):
    from utils import credential_store, task_openai

    secret = "sk-synthetic-openai-test-key-01514"
    # Dedicated Desktop Agent OpenAI key is strictly isolated from Dictation STT key.
    monkeypatch.setattr(credential_store, "load_openai_api_key", lambda: "sk-stt-only-must-not-leak")
    monkeypatch.setattr(credential_store, "load_agent_api_key", lambda rid: None)
    assert task_openai.resolve_openai_key() == ""
    monkeypatch.setattr(credential_store, "load_agent_api_key", lambda rid: secret if rid == "openai_paid" else None)
    assert task_openai.resolve_openai_key() == secret
    assert task_openai.normalize_model("gpt-6.2-sol") == "gpt-6.2-sol"
    assert task_openai.normalize_model("gpt-6.3-astra") == "gpt-6.3-astra"
    assert task_openai.normalize_model("unknown-model") == task_openai.DEFAULT_OPENAI_TASK_MODEL

    sent = []

    def poster(key, body):
        sent.append((key, json.loads(body.decode("utf-8"))))
        return {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(answer("click 500 500")),
                        }
                    ],
                }
            ],
        }

    frame = Image.new("RGB", (320, 180), "white")
    result = task_openai.next_action(secret, "gpt-6.1-terra", '{"goal":"test"}', frame, lambda: True, poster=poster)
    assert result == answer("click 500 500")
    assert len(sent) == 1
    used_key, payload = sent[0]
    assert used_key == secret
    assert payload["model"] == "gpt-6.1-terra"
    assert payload["store"] is False
    assert payload["text"]["format"]["strict"] is True
    assert payload["text"]["format"]["type"] == "json_schema"
    content = payload["input"][0]["content"]
    assert content[0]["type"] == "input_text"
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert secret not in json.dumps(payload)


def test_dual_monitor_mapping_overhang_and_dead_zone_rejection(monkeypatch):
    # Display 1: 2560x1440 at (0, 0); Display 2: 1920x1080 at (2560, 0)
    # Virtual desktop: (0, 0, 4480, 1440); dead zone: x >= 2560 and y >= 1080
    def on_monitor(x, y):
        return (0 <= x < 2560 and 0 <= y < 1440) or (2560 <= x < 4480 and 0 <= y < 1080)

    monkeypatch.setattr(win, "point_on_monitor", on_monitor)
    raw = Image.new("RGB", (4480, 1440), "white")
    scaled = desk.downscale(raw, 2048)
    desktop_box = (0, 0, 4480, 1440)
    table, hits, lines = desk.table_for(1, desktop_box, [], "Dual monitor test")
    view = desk.View(
        TARGET, desktop_box, table, hits,
        dict(app="Chrome", controls=lines, image_size=list(scaled.size), zoomed=False),
        scaled, (), scope="desktop", raw_image=raw, raw_bounds=desktop_box,
    )

    # Display 1 interior point
    c1 = tasks.parse_action(answer("click 250 500"), view)
    px1, py1 = view.pixel(c1.args["x"], c1.args["y"])
    assert 0 <= px1 < 2560 and 0 <= py1 < 1440

    # Display 2 interior point (x in 2560..4480, y in 0..1080)
    c2 = tasks.parse_action(answer("click 750 400"), view)
    px2, py2 = view.pixel(c2.args["x"], c2.args["y"])
    assert 2560 <= px2 < 4480 and 0 <= py2 < 1080

    # Overhanging seam around x=2533 (Display 1 edge) and x=2600 (Display 2 edge)
    seam_left = tasks.parse_action(answer("click 565 300"), view)
    assert 2500 <= view.pixel(seam_left.args["x"], seam_left.args["y"])[0] < 2560
    seam_right = tasks.parse_action(answer("click 585 300"), view)
    assert 2560 <= view.pixel(seam_right.args["x"], seam_right.args["y"])[0] < 2660

    # Dead zone: x >= 2560 and y >= 1080 must reject cleanly
    dead = tasks.parse_action(answer("click 800 900"), view)
    with pytest.raises(Unavailable, match="outside your monitors"):
        view.pixel(dead.args["x"], dead.args["y"])


def test_password_manager_blackout_and_sensitive_redaction(monkeypatch):
    from utils import desktop_windows as dw, screen_vision

    disp = dw.Display(1, (0, 0, 2560, 1400), True)
    vault_row = dw.Window(desktop.Target(90, 91, 0, "Bitwarden"), "Bitwarden Vault", disp, False)
    notes_row = dw.Window(desktop.Target(92, 93, 0, "Notepad"), "Notes - Notepad", disp, False)
    min_row = dw.Window(desktop.Target(94, 95, 0, "1Password"), "1Password", disp, True)

    monkeypatch.setattr(win, "virtual_screen", lambda: (0, 0, 400, 300))
    monkeypatch.setattr(win, "redaction_bounds", lambda t: (40, 50, 200, 180) if t.hwnd == 90 else (0, 0, 100, 100))
    monkeypatch.setattr(screen_vision, "capture", lambda box: Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255)))

    boxes = screen_vision.sensitive_boxes([vault_row, notes_row, min_row])
    assert boxes == [(40, 50, 200, 180)]
    img, box = screen_vision.capture_desktop([vault_row, notes_row, min_row])
    assert box == (0, 0, 400, 300)
    assert img.getpixel((100, 100)) == (18, 22, 30)  # blacked out
    assert img.getpixel((10, 10)) == (255, 255, 255)  # untouched ordinary desktop


def test_inspect_zoom_1to1_crop_and_coordinate_mapping(monkeypatch):
    from utils import screen_vision

    raw = Image.new("RGB", (4480, 1440), "white")
    raw.paste((220, 30, 30), (3000, 400, 3040, 440))
    desktop_box = (0, 0, 4480, 1440)
    crop, zoom_box = screen_vision.crop_zoom(raw, desktop_box, (2950, 350, 3150, 550))
    assert zoom_box[2] - zoom_box[0] >= 480 and zoom_box[3] - zoom_box[1] >= 320
    assert crop.size == (zoom_box[2] - zoom_box[0], zoom_box[3] - zoom_box[1])

    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: True)
    table, hits, lines = desk.table_for(2, zoom_box, [], "Click red icon")
    zoom_view = desk.View(
        TARGET, zoom_box, table, hits,
        dict(app="Chrome", controls=lines, image_size=list(crop.size), zoomed=True, zoom_box=list(zoom_box)),
        crop, (), scope="zoom", raw_image=raw, raw_bounds=desktop_box,
    )
    click_cmd = tasks.parse_action(answer("click 500 500"), zoom_view)
    px, py = zoom_view.pixel(click_cmd.args["x"], click_cmd.args["y"])
    assert abs(px - 3050) <= 5 and abs(py - 450) <= 5


def test_autonomous_risk_gate_pauses_only_high_consequence_actions():
    view = screen(1, "Save", "Accept all", "Close", "Subscribe to newsletter", "Pay Now", "Delete Account", "Sign in", "Start subscription")
    by_name = {h.name: (k, h) for k, h in view.hits.items()}

    # Harmless actions (including newsletter checkboxes) run autonomously in Skydive mode
    for label in ("Save", "Accept all", "Close", "Subscribe to newsletter"):
        cid, hit = by_name[label]
        cmd = tasks.parse_action(answer(f"click #{cid}"), view)
        assert not tasks.review_needed(cmd, "Save the document", hit, None, autonomous=True)

    open_cmd = tasks.parse_action(answer('open "Notepad"'), view)
    assert not tasks.review_needed(open_cmd, "Open Notepad", None, None, autonomous=True)

    win_cmd = tasks.parse_action(answer('window "Move Notepad to screen 2"'), view)
    assert not tasks.review_needed(win_cmd, "Move Notepad to screen 2", None, None, autonomous=True)

    img_view = screen(2, "Search", image=Image.new("RGB", (600, 400), "white"))
    vis_click = tasks.parse_action(answer("click 400 300"), img_view)
    assert not tasks.review_needed(vis_click, "Click button", None, None, autonomous=True)

    safe_type = tasks.parse_action(answer('type "Hello world\\nLine two"'), img_view)
    assert not tasks.review_needed(safe_type, "Write a note", None, None, autonomous=True)

    # High-consequence actions (payments, paid subscriptions, deletions, credentials) ALWAYS pause
    for label in ("Pay Now", "Delete Account", "Sign in", "Start subscription"):
        cid, hit = by_name[label]
        cmd = tasks.parse_action(answer(f"click #{cid}"), view)
        assert tasks.review_needed(cmd, "Do task", hit, None, autonomous=True)

    secret_type = tasks.parse_action(answer('type "my password is 123"'), img_view)
    assert tasks.review_needed(secret_type, "Enter form", None, None, autonomous=True)

    del_press = tasks.parse_action(answer("press del"), view)
    assert tasks.review_needed(del_press, "Delete the selected files", None, None, autonomous=True)
    assert not tasks.review_needed(del_press, "Edit draft text", None, None, autonomous=True)


def test_multiline_typing_browser_vs_notepad_and_chrome_inner_focus(monkeypatch):
    import utils.windows_input as windows_input

    sent_chunks = []
    sent_keys = []
    monkeypatch.setattr(windows_input, "send_unicode_input",
                        lambda text, **kw: sent_chunks.append((text, kw)) or True)
    monkeypatch.setattr(windows_input, "try_sendinput_paste", lambda *a, **kw: False)
    monkeypatch.setattr(windows_input, "is_console_window", lambda hwnd: False)
    monkeypatch.setattr(windows_input, "get_class_name", lambda hwnd: "Chrome_WidgetWin_1" if hwnd == 1 else "Notepad")
    monkeypatch.setattr(windows_input, "get_focused_control", lambda: 555)
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_keys.append(keys))
    monkeypatch.setattr(win, "protect", lambda *_: None)
    monkeypatch.setattr(win, "cursor", lambda: (100, 100))

    chrome = desktop.Target(1, 10, 11, "Chrome")
    notepad = desktop.Target(2, 20, 21, "Notepad")

    # Chrome multiline uses Shift+Enter between lines
    monkeypatch.setattr(desktop, "foreground", lambda: chrome)
    assert desk.type_focused("Line 1\nLine 2\nLine 3", lambda: True, lambda p: None) == "Text sent to focused field"
    assert [c[0] for c in sent_chunks] == ["Line 1", "Line 2", "Line 3"]
    assert sent_keys == [(16, 13), (16, 13)]

    # Notepad multiline uses Enter between lines and accepts up to 2000 chars
    sent_chunks.clear()
    sent_keys.clear()
    monkeypatch.setattr(desktop, "foreground", lambda: notepad)
    long_text = ("a" * 900) + "\n" + ("b" * 900)
    assert desk.type_focused(long_text, lambda: True, lambda p: None) == "Text sent to focused field"
    assert len(sent_chunks) == 2 and sent_keys == [(13,)]

    with pytest.raises(Unavailable, match="2000"):
        desk.type_focused("x" * 2001, lambda: True, lambda p: None)

    # Chrome inner-focus resilience in fill(): clicking container focuses inner edit node
    hit = Hit(chrome, "edit", "Search", (10, 10, 100, 30), "outer-id", raw_name="Search")
    monkeypatch.setattr(desktop, "foreground", lambda: chrome)
    monkeypatch.setattr(win, "dispatch", lambda *a: "Click sent")
    monkeypatch.setattr(desk, "focused", lambda target: ("inner-child-id", "document"))
    monkeypatch.setattr(win, "probe_point", lambda *_: [
        dict(id="inner-child-id", role="document"), dict(id="outer-id", role="edit")])
    assert desk.fill(hit, "hello", lambda: True, lambda p: None) == "Text sent to selected field"


def test_multi_window_open_builtin_apps_and_window_arrangement(monkeypatch):
    from utils import desktop_windows as dw

    d1 = dw.Display(1, (0, 0, 2560, 1400), True)
    d2 = dw.Display(2, (2560, 0, 4480, 1040), False)
    n1 = dw.Window(desktop.Target(10, 100, 0, "Notepad"), "SourceNotes - Notepad", d1, False)
    n2 = dw.Window(desktop.Target(20, 200, 0, "Notepad"), "DestNotes - Notepad", d2, False)

    # Title match picks exact window
    assert desk._choose_matching_window([n1, n2], n1.target, "DestNotes") is n2
    # Generic app match while n1 is already active cycles to n2
    assert desk._choose_matching_window([n1, n2], n1.target, "Notepad") is n2
    # Generic app match from another app picks topmost visible (n1)
    assert desk._choose_matching_window([n1, n2], TARGET, "Notepad") is n1

    # Terminals/IDEs allowed; password managers/regedit still blocked
    assert not desk.BLOCKED.search("powershell")
    assert not desk.BLOCKED.search("Windows Terminal")
    assert not desk.BLOCKED.search("Visual Studio Code")
    for blocked in ("1Password", "Bitwarden", "KeePassXC", "regedit", "Credential Manager"):
        assert desk.BLOCKED.search(blocked)

    # Built-in apps resolution
    assert desk._builtin_exe("settings") == "ms-settings:"

    # Window arrangement via window "..." action
    operated = []
    monkeypatch.setattr(dw, "inventory", lambda active: ([n1, n2], [d1, d2]))
    monkeypatch.setattr(dw, "operate", lambda row, task, valid, begin, fg: operated.append((row, task)) or "Verified · Moved to screen 2")
    view = screen(1, "Text")
    cmd = tasks.parse_action(answer('window "Move SourceNotes to screen 2"'), view)
    assert cmd.verb == "window" and cmd.args["task"].action == "move" and cmd.args["task"].destination == "2"
    res = desk.arrange_window(view, cmd.args["task"], lambda: True, lambda: True)
    assert res == "Verified · Moved to screen 2"
    assert operated[0][0] is n1


def _openai_rig(monkeypatch, tmp_path, *, screens, replies):
    app = SimpleNamespace(settings={}, client_enabled=True, _transcription_state_lock=threading.RLock(),
                          is_transcription_busy=lambda: False)
    live = SimpleNamespace(target=TARGET, actions=[], replies=list(replies), screens=list(screens), contexts=[])
    cmd = live.cmd = Commands(app, SimpleNamespace(foreground=lambda: live.target))
    cmd.decision = command_ai.Decision(command_ai.Usage(tmp_path / "usage.sqlite"))
    cmd.configure(True, True, True, "f8")
    cmd.openai_key = "sk-synthetic-test-key"
    cmd.set_task_provider("openai", "gpt-6.1-terra")
    cmd.assistant.enabled = cmd.assistant.tasks = True

    def observe(sequence, target, goal, share_image, valid, **options):
        assert valid() and share_image and options.get("full_desktop") is True
        return live.screens.pop(0) if len(live.screens) > 1 else live.screens[0]

    def openai_next(key, model, context, frame, valid, **kw):
        assert key == "sk-synthetic-test-key" and model == "gpt-6.1-terra"
        live.contexts.append(json.loads(context))
        return live.replies.pop(0)

    def settle(self, cmd_obj, view):
        self.job.changing_window = False
        self.job.delivered = None
        return self.observe()

    monkeypatch.setattr(desk, "observe", observe)
    monkeypatch.setattr(tasks.Runner, "settle", settle)
    monkeypatch.setattr(task_model.task_openai, "next_action", openai_next)
    monkeypatch.setattr(desk, "focused", lambda target: ("mock-focus", "edit"))
    monkeypatch.setattr(win, "protect", lambda *_: None)
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: (0 <= x < 2560 and 0 <= y < 1440) or (2560 <= x < 4480 and 0 <= y < 1080))
    monkeypatch.setattr(win, "window_at", lambda pt: (TARGET.hwnd, TARGET.pid, "Chrome", "Chrome"))
    monkeypatch.setattr(desk.screen_vision, "read_text", lambda img: [])

    def run(goal="Copy value and finish"):
        assert cmd.run_text(goal)
        cmd.worker.join(10)
        assert not cmd.busy(), cmd.message

    live.run = run
    return live


def _desktop_view(n, color="white", label="Ready", target=TARGET):
    raw = Image.new("RGB", (4480, 1440), color)
    img = desk.downscale(raw, 2048)
    box = (0, 0, 4480, 1440)
    rows = [Hit(target, "button", label, (100, 100, 80, 28), str(n), raw_name=label)]
    table, hits, lines = desk.table_for(n, box, rows, "test")
    prompt = dict(app=target.app, controls=lines, image_size=list(img.size), zoomed=False,
                  open_windows=[dict(app=target.app, title=label, screen=1, minimized=False, active=True)])
    return desk.View(target, box, table, hits, prompt, img, (), scope="desktop",
                     raw_image=raw, raw_bounds=box, target_bounds=(50, 50, 500, 400))


def test_clipboard_sequence_verification_and_unchanged_screen_completion(monkeypatch, tmp_path):
    seq = iter([10, 11])
    monkeypatch.setattr(desk, "clipboard_sequence", lambda: next(seq))
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: None)
    monkeypatch.setattr(tasks.time, "sleep", lambda _: None)

    v1 = _desktop_view(1, color="white", label="Source")
    v2 = _desktop_view(2, color="white", label="Source")  # Pixels identical after Ctrl+C!
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v2],
        replies=[answer("press ctrl+c"), answer('done "Clipboard updated"')],
    )
    live.run("Copy the selected text")
    assert "OpenAI (gpt-6.1-terra) reports completion" in live.cmd.message
    assert live.contexts[-1]["previous_steps"][0]["observed"] == "Verified · Clipboard updated"


def test_recoverable_error_self_correction_and_dead_zone_recovery(monkeypatch, tmp_path):
    v1 = _desktop_view(1, color="white", label="Start")
    v2 = _desktop_view(2, color="black", label="DoneLabel")
    clicked = []
    monkeypatch.setattr(win, "click_point", lambda pt, valid, arrived, g: clicked.append(pt) or arrived(pt) or "Click sent")
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white"))

    # Turn 1 clicks dead zone (800, 900 -> x>=2560, y>=1080), recovers cleanly without crashing,
    # Turn 2 clicks valid Display 1 point (250, 400), Turn 3 finishes!
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v1, v2],
        replies=[answer("click 800 900"), answer("click 250 400"), answer('done "DoneLabel"')],
    )
    live.run("Task: click the button")
    assert len(clicked) == 1 and clicked[0][0] < 2560
    assert "Error (no input sent)" in live.contexts[1]["previous_steps"][0]["observed"]
    assert "reports completion" in live.cmd.message


def test_coordinate_jitter_loop_guard_stops_repeated_clicks_without_progress(monkeypatch, tmp_path):
    v = _desktop_view(1, color="white", label="Stuck")
    clicked = []
    monkeypatch.setattr(win, "click_point", lambda pt, valid, arrived, g: clicked.append(pt) or arrived(pt) or "Click sent")
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white"))

    # Three clicks within 24px of each other on unchanged screen trigger loop guard on 3rd click
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v, v, v, v, v, v],
        replies=[answer("click 250 400"), answer("click 252 403"), answer("click 248 398")],
    )
    live.run("Task: click stuck control")
    assert len(clicked) == 2
    assert "Repeated click without progress" in live.cmd.message


def test_openai_runner_window_management_and_autonomous_risk_pause(monkeypatch, tmp_path):
    import time

    # 1. Window move completes autonomously without pausing for review
    arranged = []
    monkeypatch.setattr(desk, "arrange_window", lambda view, task, valid, begin: arranged.append(task) or "Verified · Moved to screen 2")
    v1 = _desktop_view(1, color="white", label="Notes")
    v2 = _desktop_view(2, color="black", label="Notes")
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v2],
        replies=[answer('window "Move Notepad to screen 2"'), answer('done "Moved to screen 2"')],
    )
    live.run("Task: move Notepad to screen 2")
    assert len(arranged) == 1 and arranged[0].action == "move" and arranged[0].destination == "2"
    assert "reports completion" in live.cmd.message

    # 2. High-consequence "Pay Now" button pauses in review phase until approved/cancelled
    pay_view = _desktop_view(1, color="white", label="Pay Now")
    live2 = _openai_rig(
        monkeypatch, tmp_path,
        screens=[pay_view],
        replies=[answer("click #1")],
    )
    dispatched = []
    monkeypatch.setattr(win, "dispatch", lambda hit, *a: dispatched.append(hit.name) or "Click sent")
    assert live2.cmd.run_text("Task: buy the item")
    deadline = time.monotonic() + 2.0
    while live2.cmd.phase != "review" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert live2.cmd.phase == "review" and not dispatched
    live2.cmd.cancel()
    live2.cmd.worker.join(2)
    assert not live2.cmd.busy() and not dispatched


def test_dual_monitor_small_active_window_change_detected_and_native_crop_ocr(monkeypatch):
    raw_a = Image.new("RGB", (4480, 1440), "white")
    raw_b = raw_a.copy()
    # Small 35x20 edit inside a 320x480 Calculator window on a huge 4480x1440 desktop
    raw_b.paste((0, 0, 0), (120, 120, 155, 140))
    box = (0, 0, 4480, 1440)
    win_box = (80, 80, 400, 560)
    img_a = desk.downscale(raw_a, 2048)
    img_b = desk.downscale(raw_b, 2048)
    table, hits, lines = desk.table_for(1, box, [], "calc")
    va = desk.View(TARGET, box, table, hits, dict(app="Calculator", controls=lines, image_size=list(img_a.size)),
                   img_a, (), scope="desktop", raw_image=raw_a, raw_bounds=box, target_bounds=win_box)
    vb = desk.View(TARGET, box, table, hits, dict(app="Calculator", controls=lines, image_size=list(img_b.size)),
                   img_b, (), scope="desktop", raw_image=raw_b, raw_bounds=box, target_bounds=win_box)
    assert va.changed(vb)

    seen_sizes = []

    def fake_ocr(image):
        seen_sizes.append(image.size)
        return [[{"text": "611", "rect": [10, 10, 30, 20]}]]

    monkeypatch.setattr(desk.screen_vision, "read_text", fake_ocr)
    assert vb.corroborates("611")
    assert seen_sizes == [(320, 480)]  # Used crisp 1:1 active-window crop, not blurry stitched frame!


def test_open_builtin_app_ignores_unrelated_window_with_matching_title(monkeypatch):
    from utils import desktop_windows as dw

    d1 = dw.Display(1, (0, 0, 2560, 1400), True)
    notepad = dw.Window(desktop.Target(10, 100, 0, "Notepad"), "settings_start.txt - Notepad", d1, False)
    settings_win = dw.Window(desktop.Target(20, 200, 0, "Settings"), "Settings", d1, False)
    view = screen(1, "Text")
    view.windows = (notepad,)

    launched = []
    focused = []
    monkeypatch.setattr(desk.os, "startfile", lambda target, op="open": launched.append((target, op)), raising=False)
    monkeypatch.setattr(dw, "operate", lambda row, task, *a: focused.append(row) or "Verified · Window focused")

    # With only "settings_start.txt - Notepad" open, open "Settings" must launch ms-settings:, not focus Notepad
    assert desk.open_target(view, "Settings", lambda: True, lambda: True) == "Requested app launch"
    assert launched == [("ms-settings:", "open")] and not focused

    # Once a real Settings window is open, open "Settings" focuses it cleanly
    view.windows = (notepad, settings_win)
    launched.clear()
    assert desk.open_target(view, "Settings", lambda: True, lambda: True) == "Verified · Window focused"
    assert focused == [settings_win] and not launched


def test_protect_allows_default_input_desktop_during_transient_null_focus(monkeypatch):
    # During ShowWindowAsync(9) restore, get_focused_control() can briefly return 0
    # while the input desktop is still "default" and the target window is ordinary.
    monkeypatch.setattr(win, "_default_input_desktop", lambda: True)
    monkeypatch.setattr(win, "_ordinary_process", lambda pid: True)
    fake_user = SimpleNamespace(
        GetWindowThreadProcessId=lambda hwnd, ptr: setattr(ptr._obj, "value", 42) or 1,
        IsWindowVisible=lambda hwnd: True,
        IsIconic=lambda hwnd: True,
    )
    monkeypatch.setattr(win.ctypes, "windll", SimpleNamespace(user32=fake_user), raising=False)
    monkeypatch.setattr("utils.dictation_integration.desktop_target", lambda: None)

    target = desktop.Target(99, 42, 0, "File Explorer")
    monkeypatch.setattr("utils.desktop_windows._title", lambda hwnd: "Ordinary folder")
    win.protect(target, allow_minimized=True)
    monkeypatch.setattr("utils.desktop_windows._title", lambda hwnd: "Bitwarden vault")
    with pytest.raises(win.ProtectedField):
        win.protect(target, allow_minimized=True)

    # Still fails closed when active input desktop is not "default" (e.g. UAC/Winlogon)
    monkeypatch.setattr(win, "_default_input_desktop", lambda: False)
    with pytest.raises(Unavailable, match="ordinary Windows app"):
        win.protect(target, allow_minimized=True)


def test_autonomous_duplicate_el_type_self_corrects_without_resending(monkeypatch, tmp_path):
    typed = []

    def fake_fill(hit, text, valid, arrived):
        typed.append((hit.name, text))
        arrived(hit.center)
        return "Text sent to selected field"

    monkeypatch.setattr(desk, "fill", fake_fill)

    def form_view(n, color="white", label="Full Name"):
        raw = Image.new("RGB", (4480, 1440), color)
        img = desk.downscale(raw, 2048)
        box = (0, 0, 4480, 1440)
        rows = [
            Hit(TARGET, "edit", "Full Name", (100, 100, 200, 28), "field-name", raw_name="Full Name"),
            Hit(TARGET, "edit", "Email", (100, 150, 200, 28), "field-email", raw_name="Email"),
        ]
        table, hits, lines = desk.table_for(n, box, rows, "Fill form")
        prompt = dict(app=TARGET.app, controls=lines, image_size=list(img.size), zoomed=False,
                      open_windows=[dict(app=TARGET.app, title=label, screen=1, minimized=False, active=True)])
        return desk.View(TARGET, box, table, hits, prompt, img, (), scope="desktop",
                         raw_image=raw, raw_bounds=box, target_bounds=(50, 50, 500, 400))

    v1 = form_view(1, color="white", label="Form")
    v2 = form_view(2, color="gray", label="Form")
    v3 = form_view(3, color="black", label="Submitted")
    name_id = next(k for k, h in v1.hits.items() if h.name == "Full Name")
    email_id = next(k for k, h in v1.hits.items() if h.name == "Email")

    # Turn 1 types Full Name; Turn 2 accidentally repeats Full Name -> zero input sent, self-corrects;
    # Turn 3 types Email; Turn 4 finishes cleanly!
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v2, v2, v3],
        replies=[
            answer(f'type #{name_id} "Elena Vance"'),
            answer(f'type #{name_id} "Elena Vance"'),
            answer(f'type #{email_id} "elena@example.com"'),
            answer('done "Submitted"'),
        ],
    )
    live.run("Task: fill out the form")
    assert typed == [("Full Name", "Elena Vance"), ("Email", "elena@example.com")]
    assert "Already performed that step earlier" in live.contexts[2]["previous_steps"][1]["observed"]
    assert "reports completion" in live.cmd.message


def test_patch_only_check_pixels_captures_tiny_patch_not_full_desktop(monkeypatch):
    raw = Image.new("RGB", (4480, 1440), "white")
    img = desk.downscale(raw, 2048)
    box = (0, 0, 4480, 1440)
    table, hits, lines = desk.table_for(1, box, [], "Click target")
    view = desk.View(
        TARGET, box, table, hits,
        dict(app="Chrome", controls=lines, image_size=list(img.size), zoomed=False),
        img, (), scope="desktop", raw_image=raw, raw_bounds=box,
    )
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: True)

    captured_boxes = []

    def fake_capture(pbox):
        captured_boxes.append(pbox)
        return Image.new("RGB", (pbox[2] - pbox[0], pbox[3] - pbox[1]), "white")

    monkeypatch.setattr(desk.screen_vision, "capture", fake_capture)
    view.check_pixels((500, 300))
    assert len(captured_boxes) == 1
    l, t, r, b = captured_boxes[0]
    assert (r - l) <= 72 and (b - t) <= 72  # Patch-only (<72x72), never 4480x1440!

    # Changed patch pixels still trigger StaleTarget
    monkeypatch.setattr(desk.screen_vision, "capture",
                        lambda pbox: Image.new("RGB", (pbox[2] - pbox[0], pbox[3] - pbox[1]), "black"))
    with pytest.raises(win.StaleTarget, match="visual target changed"):
        view.check_pixels((500, 300))


def test_monitor_inspect_shorthand_and_missing_monitor_recovery(monkeypatch, tmp_path):
    v1 = _desktop_view(1, color="white", label="Start")
    v1.prompt["monitors"] = [
        {"number": 1, "primary": True, "rect": [0, 0, 2560, 1440], "grid": [0, 0, 571, 1000]},
        {"number": 2, "primary": False, "rect": [2560, 0, 4480, 1080], "grid": [571, 0, 1000, 750]},
    ]
    cmd = tasks.parse_action(answer('inspect "monitor 2"'), v1)
    assert cmd.verb == "inspect" and cmd.args == {"monitor": 2}
    assert tasks.parse_action(answer("inspect display 1"), v1).args == {"monitor": 1}

    zoom_boxes = []
    v2 = _desktop_view(2, color="black", label="FoundOnD2")
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v1, v2],
        replies=[answer('inspect "monitor 9"'), answer('inspect "monitor 2"'), answer('done "FoundOnD2"')],
    )
    orig_observe = desk.observe

    def track_observe(*a, **kw):
        zoom_boxes.append(kw.get("zoom_box"))
        return orig_observe(*a, **kw)

    monkeypatch.setattr(desk, "observe", track_observe)
    live.run("Task: inspect Display 2")
    assert (2560, 0, 4480, 1080) in zoom_boxes
    assert "reports completion" in live.cmd.message


def test_reply_verb_screen_qa_zero_mutation_and_persistent_card(monkeypatch, tmp_path):
    v1 = _desktop_view(1, color="white", label="Budget Chart")
    explanation = "Cloud Hosting is over budget by $520 ($1,420 spent vs $900 limit)."
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1],
        replies=[answer(f'reply "{explanation}"')],
    )
    now = [100.0]
    live.cmd.clock = lambda: now[0]
    live.run("Task: where did I go over budget and by how much?")

    assert "replied" in live.cmd.message
    assert live.cmd.task_detail == explanation
    snap = live.cmd.snapshot()
    assert snap["replyKind"] == "reply"
    assert snap["persistentCard"] is True
    assert snap["awaitingReply"] is False
    assert snap["hasConversation"] is True
    assert "$520" not in repr(snap)  # Privacy invariant: raw reply stays out of snapshot()
    card = live.cmd.conversation_card()
    assert card["reply"] == explanation and card["persistentCard"] is True

    # Persistent card survives >10s poll() auto-wipe
    now[0] += 30.0
    live.cmd.poll()
    assert live.cmd.task_detail == explanation and live.cmd.conversation_card()["persistentCard"] is True

    # Expires cleanly after 15-minute TTL
    now[0] += 905.0
    live.cmd.poll()
    assert live.cmd.task_detail == "" and not live.cmd.snapshot()["hasConversation"]


def test_say_followup_and_esc_pause_and_steer_continuity(monkeypatch, tmp_path):
    v1 = _desktop_view(1, color="white", label="Files")
    v2 = _desktop_view(2, color="black", label="Final Verified")

    # Part A: say -> follow-up carries original_goal & pending_question into next Runner
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v1, v2],
        replies=[
            answer('say "Which file should I update: Report_Q1.txt or Report_Q2.txt?"'),
            answer('done "Final Verified"'),
        ],
    )
    live.run("Task: update the quarterly report")
    assert live.cmd.snapshot()["awaitingReply"] is True
    assert live.cmd.snapshot()["replyKind"] == "question"
    assert "Report_Q1" not in repr(live.cmd.snapshot())
    assert "Report_Q1" in live.cmd.conversation_card()["reply"]

    # Follow-up text (even without "Task:" prefix!) routes directly to Runner with conversation context
    live.screens = [v2]
    assert live.cmd.run_text("Update Report Q2 with Final Verified")
    live.cmd.worker.join(4)
    assert not live.cmd.busy(), live.cmd.message
    conv = live.contexts[-1].get("conversation")
    assert conv is not None
    assert "update the quarterly report" in conv["original_goal"].casefold()
    assert "Report_Q1.txt" in conv["pending_question"]
    assert "reports completion" in live.cmd.message
    assert live.cmd.snapshot()["awaitingReply"] is False

    # Part B: Esc Pause-and-Steer during a running autonomous task preserves goal + history
    entered = threading.Event()
    proceed = threading.Event()
    v3 = _desktop_view(3, color="white", label="Step1")
    v4 = _desktop_view(4, color="gray", label="SteeredDone")

    live2 = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v3, v4],
        replies=[],
    )
    calls = [0]

    def blocking_next(key, model, context, frame, valid, **kw):
        live2.contexts.append(json.loads(context))
        calls[0] += 1
        if calls[0] == 1:
            entered.set()
            proceed.wait(2.0)
            raise Unavailable("Task interrupted.")
        return answer('done "SteeredDone"')

    monkeypatch.setattr(task_model.task_openai, "next_action", blocking_next)
    assert live2.cmd.run_text("Task: organize desktop windows")
    assert entered.wait(2.0)
    from utils.command_panel import CommandPanel
    panel = object.__new__(CommandPanel)
    panel.commands, panel.last, panel.refresh = live2.cmd, live2.cmd.snapshot(), lambda: None
    assert panel.last["taskPhase"] == "plan" and panel.last["canSteer"]
    assert not live2.cmd.pause_from_bar(panel.last["number"] - 1)
    assert live2.cmd.busy()
    # The physical takeover hook receives mouse-down first. QML delivers
    # the same button's click on release, before the next UI refresh.
    live2.cmd.mouse(15, 20, True)
    assert live2.cmd.snapshot()["pausedTask"]
    panel._pause_dock()
    proceed.set()
    live2.cmd.worker.join(3)
    assert live2.cmd.snapshot()["pausedTask"] is True
    assert live2.cmd.snapshot()["replyKind"] == "paused"
    assert live2.cmd.snapshot()["persistentCard"] is True

    # Steering reply resumes with paused_goal in conversation context
    live2.screens = [v4]
    assert live2.cmd.run_text("Actually finish with SteeredDone")
    live2.cmd.worker.join(3)
    assert "organize desktop windows" in live2.contexts[-1]["conversation"]["paused_goal"]
    assert "reports completion" in live2.cmd.message

    # Explicit clear_conversation() wipes all continuity cleanly
    live2.cmd.clear_conversation()
    assert not live2.cmd.snapshot()["hasConversation"]
    assert live2.cmd.task_detail == ""


def test_uwp_calculator_single_char_paced_vk_typing(monkeypatch):
    import utils.windows_input as windows_input

    # Locale-independent VK_DECIMAL + numpad operators
    assert desk._vk_keys_for_char(".") == (0x6E,)
    assert desk._vk_keys_for_char(",") == (0x6E,)
    assert desk._vk_keys_for_char("*") == (0x6A,)
    assert desk._vk_keys_for_char("+") == (0x6B,)
    assert desk._vk_keys_for_char("-") == (0x6D,)
    assert desk._vk_keys_for_char("/") == (0x6F,)
    assert desk._vk_keys_for_char("=") == (13,)

    sent_keys = []
    monkeypatch.setattr(windows_input, "get_class_name", lambda hwnd: "ApplicationFrameWindow")
    monkeypatch.setattr(windows_input, "get_focused_control", lambda: 77)
    real_vk = desk._vk_keys_for_char
    monkeypatch.setattr(desk, "_vk_keys_for_char", lambda ch: real_vk(ch) if ch in ".,*+-/=" else (ord(ch.upper()),))
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_keys.append(keys))
    monkeypatch.setattr(desk.time, "sleep", lambda _: None)
    monkeypatch.setattr(win, "protect", lambda *_: None)
    monkeypatch.setattr(win, "cursor", lambda: (50, 50))

    calc = desktop.Target(77, 88, 77, "Calculator")
    monkeypatch.setattr(desktop, "foreground", lambda: calc)
    assert desk.type_focused("145*1.18=", lambda: True, lambda p: None) == "Text sent to focused field"
    assert len(sent_keys) == 9 and sent_keys[3] == (0x6A,) and sent_keys[5] == (0x6E,) and sent_keys[-1] == (13,)


def test_openai_option_fallback_drops_unsupported_reasoning_and_caches(monkeypatch):
    from utils import task_openai

    task_openai._UNSUPPORTED_OPTIONS.clear()
    seen_payloads = []

    def poster(key, body):
        data = json.loads(body.decode("utf-8"))
        seen_payloads.append(data)
        if "reasoning" in data:
            raise task_openai._RejectedOptionError(400, "Unsupported parameter: 'reasoning'")
        return {
            "status": "completed",
            "output_text": json.dumps(answer("wait 200")),
        }

    out = task_openai.next_action("sk-test", "gpt-6.1-terra", '{"goal":"hi"}', None, lambda: True, poster=poster)
    assert out == answer("wait 200")
    assert len(seen_payloads) == 2
    assert "reasoning" in seen_payloads[0] and seen_payloads[0]["prompt_cache_key"] == task_openai.PROMPT_CACHE_KEY
    assert "reasoning" not in seen_payloads[1]

    # Subsequent call uses cached skip set directly (1 request, no 400 retry!)
    out2 = task_openai.next_action("sk-test", "gpt-6.1-terra", '{"goal":"hi"}', None, lambda: True, poster=poster)
    assert out2 == answer("wait 200") and len(seen_payloads) == 3 and "reasoning" not in seen_payloads[2]
    task_openai._UNSUPPORTED_OPTIONS.clear()


def test_glide_speed_context_and_reader_client_never_retries_activate(monkeypatch):
    assert getattr(win._GLIDE_TLS, "duration", .24) == .24
    with win.glide_speed(.10):
        assert getattr(win._GLIDE_TLS, "duration") == .10
    assert getattr(win._GLIDE_TLS, "duration", .24) == .24

    calls = []

    def fake_call(payload, *, timeout=5.0, retry_eof=True):
        calls.append((payload["op"], retry_eof))
        raise EOFError("pipe closed")

    monkeypatch.setattr(win._READER_CLIENT, "call", fake_call)
    hit = Hit(TARGET, "button", "OK", (10, 10, 40, 20), "1", method="invoke")
    with pytest.raises(Unavailable, match="Activation unconfirmed"):
        win._activate(hit)
    assert calls == [("activate", False)]


def test_whitespace_tab_preservation_and_fast_long_text_paste(monkeypatch):
    import utils.windows_input as windows_input

    pasted = []
    sent_chunks = []
    sent_keys = []
    monkeypatch.setattr(windows_input, "get_class_name", lambda hwnd: "Notepad")
    monkeypatch.setattr(windows_input, "is_console_window", lambda hwnd: False)
    monkeypatch.setattr(windows_input, "get_focused_control", lambda: 21)
    monkeypatch.setattr(windows_input, "send_unicode_input", lambda text, **kw: sent_chunks.append(text) or True)
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_keys.append(keys))
    monkeypatch.setattr(win, "protect", lambda *_: None)
    monkeypatch.setattr(win, "cursor", lambda: (100, 100))

    notepad = desktop.Target(2, 20, 21, "Notepad")
    monkeypatch.setattr(desktop, "foreground", lambda: notepad)

    # Short indented code + tab preserves exact leading/trailing spaces and Tab
    monkeypatch.setattr(windows_input, "try_sendinput_paste", lambda text, **kw: pasted.append(text) or True)
    assert desk.type_focused("  return a + b\t# ok ", lambda: True, lambda p: None) == "Text sent to focused field"
    assert not pasted  # <= 120 chars stays on Unicode/key path
    assert sent_chunks == ["return a + b", "# ok"]
    assert sent_keys == [(32,), (32,), (9,), (32,)]

    # Long text (> 120 chars) uses fast clipboard-preserving paste (~40ms) with CRLF for Notepad
    long_block = "Line one " + ("x" * 130) + "\n    indented line two"
    assert desk.type_focused(long_block, lambda: True, lambda p: None) == "Text sent to focused field"
    assert len(pasted) == 1 and "\r\n    indented line two" in pasted[0]

    # When clipboard holds non-text data (try_sendinput_paste returns False), cleanly falls back
    sent_chunks.clear()
    sent_keys.clear()
    monkeypatch.setattr(windows_input, "try_sendinput_paste", lambda text, **kw: False)
    assert desk.type_focused("a" * 130 + "\n  b", lambda: True, lambda p: None) == "Text sent to focused field"
    assert sent_chunks == ["a" * 130, "b"] and sent_keys == [(13,), (32,), (32,)]


@pytest.mark.parametrize("shortcut,expected_vks", [
    ("alt+n", (18, 78)),
    ("alt+s", (18, 83)),
    ("alt+tab", (18, 9)),
    ("ctrl+shift+p", (17, 16, 80)),
    ("ctrl+p", (17, 80)),
    ("ctrl+shift+c", (17, 16, 67)),
    ("ctrl+escape", (17, 27)),
    ("win", (91,)),
])
def test_save_as_and_developer_shortcuts_parse_and_map(shortcut, expected_vks):
    view = screen(1, "Editor")
    cmd = tasks.parse_action(answer(f"press {shortcut}"), view)
    assert desk.KEYS[tuple(cmd.args["keys"])] == expected_vks


def test_cached_start_apps_and_prefix_token_fallback(monkeypatch):
    calls = [0]
    apps_json = json.dumps([
        {"Name": "WordPad", "AppID": "WordPad.AppID"},
        {"Name": "Visual Studio Code", "AppID": "VSCode.AppID"},
        {"Name": "Ubuntu 22.04 LTS", "AppID": "Ubuntu.AppID"},
    ]).encode("utf-8")

    def fake_run(*a, **kw):
        calls[0] += 1
        return SimpleNamespace(stdout=apps_json)

    monkeypatch.setattr(desk, "_START_APPS_CACHE", None)
    monkeypatch.setattr(desk.subprocess, "run", fake_run)
    monkeypatch.delattr(desk.subprocess, "CREATE_NO_WINDOW", raising=False)
    monkeypatch.setenv("SystemRoot", r"C:\Windows")

    assert desk._installed("wordpad", lambda: True) == "WordPad.AppID"
    assert desk._installed("code", lambda: True) == "VSCode.AppID"
    assert desk._installed("ubuntu", lambda: True) == "Ubuntu.AppID"  # Prefix fallback
    assert desk._installed("lts", lambda: True) == "Ubuntu.AppID"     # Token fallback
    assert calls[0] == 1  # Cached per session (single Get-StartApps invocation!)


def test_note_scratchpad_24_tick_scroll_and_auto_openai_resolution(monkeypatch, tmp_path):
    assert tasks.LIMIT == 30
    scroll_calls = []

    def fake_scroll(target, action, valid, arrived, *, point=None, ticks=3, verify=True):
        scroll_calls.append((action, ticks, verify))
        return "Scroll sent"

    monkeypatch.setattr(win, "scroll", fake_scroll)
    v1 = _desktop_view(1, color="white", label="Ledger")
    v2 = _desktop_view(2, color="black", label="Row 108")
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v2],
        replies=[
            answer('note "Row 12 = $40.00"'),
            answer("scroll 500 500 0 -100"),
            answer('note "Row 108 = $60.00"'),
            answer('done "Row 108"'),
        ],
    )
    # Also verify task_provider="" (Auto) resolves cleanly to OpenAI when no Helium/Gemini is configured!
    live.cmd.task_provider = ""
    live.run("Task: reconcile rows 12 and 108")
    assert "OpenAI (gpt-6.1-terra) reports completion · 1 action" in live.cmd.message
    assert scroll_calls == [("scroll down", 36, False)]  # Clamped to 36 ticks, verify=False!
    assert live.contexts[1]["notes"] == ["Row 12 = $40.00"]
    assert live.contexts[3]["notes"] == ["Row 12 = $40.00", "Row 108 = $60.00"]
    assert "Row 12 = $40.00" not in repr(live.cmd.snapshot())  # Privacy: notes stay out of snapshot()


def test_save_as_dialog_fill_replaces_placeholder_with_ctrl_a(monkeypatch):
    import utils.windows_input as windows_input

    sent_keys = []
    typed = []
    dialog_win = desktop.Target(55, 66, 77, "Notepad")
    hit = Hit(dialog_win, "edit", "File name:", (100, 200, 300, 24), "1148", raw_name="File name:", layer="dialog")
    monkeypatch.setattr(win, "dispatch", lambda *a: "Click sent")
    monkeypatch.setattr(desk, "focused", lambda target: ("1148", "edit"))
    monkeypatch.setattr(desktop, "foreground", lambda: dialog_win)
    monkeypatch.setattr(windows_input, "get_class_name", lambda hwnd: "#32770")
    monkeypatch.setattr(windows_input, "is_console_window", lambda hwnd: False)
    monkeypatch.setattr(windows_input, "get_focused_control", lambda: 77)
    monkeypatch.setattr(windows_input, "try_sendinput_paste", lambda *a, **kw: False)
    monkeypatch.setattr(windows_input, "send_unicode_input", lambda text, **kw: typed.append(text) or True)
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_keys.append(keys))

    assert desk.fill(hit, r"C:\temp\yt_full_notes.txt", lambda: True, lambda p: None) == "Text sent to selected field"
    assert sent_keys == [(17, 65)]  # Ctrl+A clears "*.txt" before typing path
    assert typed == [r"C:\temp\yt_full_notes.txt"]


def test_corroborates_matches_underscores_and_native_d2_console_ocr(monkeypatch):
    raw = Image.new("RGB", (4480, 1440), "black")
    img = desk.downscale(raw, 2048)
    box = (0, 0, 4480, 1440)
    d2_console = (2600, 40, 4400, 1000)
    ps = desktop.Target(88, 99, 88, "powershell")
    table, hits, lines = desk.table_for(1, box, [], "Run tests")
    # Simulate stale/partial local_ocr on prompt + native D2 OCR reading underscores as spaces
    view = desk.View(
        ps, box, table, hits,
        dict(app="powershell", controls=lines, image_size=list(img.size), local_ocr=["PS C:\\> python test.py"]),
        img, (), scope="desktop", raw_image=raw, raw_bounds=box, target_bounds=d2_console,
    )
    ocr_sizes = []

    def fake_ocr(candidate):
        ocr_sizes.append(candidate.size)
        return [
            [{"text": "ALL", "rect": [10, 10, 30, 16]}, {"text": "TESTS", "rect": [45, 10, 50, 16]},
             {"text": "PASS:", "rect": [100, 10, 45, 16]}, {"text": "42", "rect": [150, 10, 20, 16]}],
        ]

    monkeypatch.setattr(desk.screen_vision, "read_text", fake_ocr)
    assert view.corroborates("ALL_TESTS_PASS: 42") is True
    assert ocr_sizes == [(1800, 960)]  # Native 1:1 Display 2 crop!


def test_lively_media_check_pixels_allows_continuous_motion_but_blocks_static_popups_and_review(monkeypatch):
    raw = Image.new("RGB", (4480, 1440), "white")
    img = desk.downscale(raw, 2048)
    box = (0, 0, 4480, 1440)
    win_box = (2560, 0, 4480, 1080)
    chrome_target = desktop.Target(555, 777, 1, "Chrome")
    table, hits, lines = desk.table_for(1, box, [], "Maximize video")
    view = desk.View(
        chrome_target, box, table, hits,
        dict(app="Chrome", controls=lines, image_size=list(img.size), zoomed=False),
        img, (), scope="desktop", raw_image=raw, raw_bounds=box,
        window_bounds={(555, 777): win_box},
    )
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: True)
    monkeypatch.setattr(win, "window_at", lambda pt: (555, 777, "Chrome", "Video - Browser"))
    monkeypatch.setattr(win, "bounds", lambda t: win_box)
    monkeypatch.setattr(desk.time, "sleep", lambda _: None)

    # 1. Continuously animating video (each 75ms frame changes significantly) -> allowed when allow_lively=True
    video_frames = iter([
        Image.new("RGB", (72, 72), (50, 50, 50)),
        Image.new("RGB", (72, 72), (130, 130, 130)),
        Image.new("RGB", (72, 72), (220, 220, 220)),
    ])
    monkeypatch.setattr(desk.screen_vision, "capture", lambda pbox: next(video_frames))
    view.check_pixels((700, 300), allow_lively=True)

    # 2. Reviewed click (allow_lively=False) STILL raises StaleTarget on animated media
    monkeypatch.setattr(desk.screen_vision, "capture", lambda pbox: Image.new("RGB", (72, 72), (40, 40, 40)))
    with pytest.raises(win.StaleTarget, match="visual target changed"):
        view.check_pixels((700, 300), allow_lively=False)

    # 3. Static popup that jumped once and stopped moving STILL raises StaleTarget even with allow_lively=True
    static_popup = iter([
        Image.new("RGB", (72, 72), (20, 20, 20)),
        Image.new("RGB", (72, 72), (20, 20, 20)),
        Image.new("RGB", (72, 72), (20, 20, 20)),
    ])
    monkeypatch.setattr(desk.screen_vision, "capture", lambda pbox: next(static_popup))
    with pytest.raises(win.StaleTarget, match="visual target changed"):
        view.check_pixels((700, 300), allow_lively=True)

    # 4. Different window / popup HWND at clicked point STILL raises StaleTarget even if animating
    monkeypatch.setattr(win, "window_at", lambda pt: (999, 888, "Dialog", "Unexpected Popup"))
    moving_popup = iter([
        Image.new("RGB", (72, 72), (40, 40, 40)),
        Image.new("RGB", (72, 72), (120, 120, 120)),
        Image.new("RGB", (72, 72), (210, 210, 210)),
    ])
    monkeypatch.setattr(desk.screen_vision, "capture", lambda pbox: next(moving_popup))
    with pytest.raises(win.StaleTarget, match="visual target changed"):
        view.check_pixels((700, 300), allow_lively=True)


def test_hover_move_action_wake_nudge_and_no_spatial_click_conflict(monkeypatch, tmp_path):
    v1 = _desktop_view(1, color="white", label="HiddenBar")
    v2 = _desktop_view(2, color="gray", label="FullscreenBtn")
    v3 = _desktop_view(3, color="black", label="Fullscreen")
    v3.prompt["open_windows"] = [
        {"app": "Chrome", "title": "Player", "screen": 2, "minimized": False,
         "active": True, "maximized": False, "fullscreen": True},
    ]
    v3.prompt["active_window_state"] = "fullscreen"

    # Parsing supports move / hover aliases (scaling NORM1000 -> image pixels), requires image, never requires review
    cmd_move = tasks.parse_action(answer("move 700 400"), v1)
    assert cmd_move.verb == "move"
    assert cmd_move.args["x"] == round(700 * v1.image.width / 1000) or abs(cmd_move.args["x"] - 700 * v1.image.width / 1000) <= 1
    assert cmd_move.args["y"] == round(400 * v1.image.height / 1000) or abs(cmd_move.args["y"] - 400 * v1.image.height / 1000) <= 1
    assert tasks.parse_action(answer("hover 700 400"), v1).verb == "move"
    assert tasks.review_needed(cmd_move, "Maximize the video", None, None, autonomous=True) is False
    assert tasks.review_needed(cmd_move, "Maximize the video", None, None, autonomous=False) is False

    moved_points = []
    clicked_points = []
    with monkeypatch.context() as m:
        m.setattr(win, "point_on_monitor", lambda x, y: True)
        m.setattr(win, "move_point", lambda pt, valid: moved_points.append(pt) or "Pointer moved")
        m.setattr(win, "click_point", lambda pt, valid, arrived, gesture: (arrived(pt), clicked_points.append((pt, gesture))) and "Click sent")
        m.setattr(win, "window_at", lambda pt: (123, 45, "Chrome", "Player"))
        m.setattr(desk.View, "check_pixels", lambda *a, **kw: None)
        m.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (24, 24), "gray"))
        m.setattr(desk.screen_vision, "read_text", lambda img: [])

        live = _openai_rig(
            m, tmp_path,
            screens=[v1, v2, v3],
            replies=[
                answer("move 700 400"),
                answer("click 700 400"),
                answer('done "Video is now playing in fullscreen"'),
            ],
        )
        live.run("Maximize the playing video")
        assert len(moved_points) == 1
        assert len(clicked_points) == 1
        assert "reports completion" in live.cmd.message

    # Verify win.move_point nudges 3px when cursor is already within 2px of dest
    glides = []
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: True)
    monkeypatch.setattr(win, "_default_input_desktop", lambda: True)
    monkeypatch.setattr(win, "_ordinary_process", lambda pid: True)
    monkeypatch.setattr(win, "window_at", lambda pt: (123, 45, "Chrome", "Player"))
    monkeypatch.setattr(win, "cursor", lambda: (3200, 500))
    monkeypatch.setattr(win, "_wait_free", lambda valid, timeout=.25: True)
    monkeypatch.setattr(win, "glide", lambda pt, valid: glides.append(pt))
    assert win.move_point((3200, 500), lambda: True) == "Pointer moved"
    assert glides == [(3197, 500), (3200, 500)]


def test_general_keyboard_resolution_blocks_dangerous_chords_and_gates_alt_f4():
    # General single keys and safe combos work across all media/desktop apps
    assert desk.resolve_keys(("f",)) == (ord("F"),)
    assert desk.resolve_keys(("m",)) == (ord("M"),)
    assert desk.resolve_keys(("j",)) == (ord("J"),)
    assert desk.resolve_keys(("l",)) == (ord("L"),)
    assert desk.resolve_keys(("f11",)) == (0x7A,)
    assert desk.resolve_keys(("0",)) == (0x30,)
    assert desk.resolve_keys(("option", "return")) == (0x12, 0x0D)
    assert desk.resolve_keys(("cmd", "up")) == (0x5B, 0x26)
    assert desk.resolve_keys(("mute",)) == (0xAD,)
    assert desk.resolve_keys((",",)) == (0xBC,)
    assert desk.resolve_keys((".",)) == (0xBE,)

    # Dangerous OS chords are ALWAYS refused regardless of modifier order
    for blocked in (
        ("control", "option", "forwarddelete"),
        ("option", "control", "delete"),
        ("cmd", "l"),
        ("cmd", "r"),
        ("cmd", "x"),
        ("control", "shift", "escape"),
        ("control", "option", "f4"),
    ):
        assert desk.resolve_keys(blocked) is None

    # Alt+F4 requires review unless goal explicitly asks to close/quit/exit
    v = _desktop_view(1)
    alt_f4 = tasks.parse_action(answer("press alt+f4"), v)
    assert tasks.review_needed(alt_f4, "Maximize the video", None, None, autonomous=True) is True
    assert tasks.review_needed(alt_f4, "Close this Notepad window", None, None, autonomous=True) is False
    # Shift+Delete always requires review
    shift_del = tasks.parse_action(answer("press shift+del"), v)
    assert tasks.review_needed(shift_del, "Clean up text", None, None, autonomous=True) is True


def test_visual_only_fullscreen_done_corroboration_drag_arrived_and_settle_transient_none(monkeypatch, tmp_path):
    # 1. Visual-only completion succeeds after a verified visual/structural delta (no OCR text needed!)
    v1 = _desktop_view(1, color="white", label="BrowserChrome")
    v2 = _desktop_view(2, color="black", label="")
    v2.prompt["controls"] = []
    v2.prompt["open_windows"] = [
        {"app": "Chrome", "title": "Movie", "screen": 2, "minimized": False,
         "active": True, "maximized": False, "fullscreen": True},
    ]
    v2.prompt["active_window_state"] = "fullscreen"

    sent_keys = []
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_keys.append(keys))
    monkeypatch.setattr(desk, "focused", lambda target: ("1", "button"))
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v2],
        replies=[answer("press f"), answer('done "Video fills screen 2"')],
    )
    live.run("Make the playing video fullscreen")
    assert sent_keys == [(ord("F"),)]
    assert "reports completion" in live.cmd.message

    # 2. Zero-mutation done with uncorroborated text is STILL rejected
    monkeypatch.setattr(desk.screen_vision, "read_text", lambda img: [])
    v_only = _desktop_view(1, color="white", label="Blank")
    live2 = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v_only, v_only, v_only, v_only],
        replies=[answer('done "Already fullscreen"')] * 4,
    )
    live2.run("Make the video fullscreen")
    assert "Could not verify" in live2.cmd.message

    # 3. drag() calls arrived(start) before mouse-down so hooks recognize synthetic drags
    arrived_pts = []
    with monkeypatch.context() as m:
        m.setattr(win, "point_on_monitor", lambda x, y: True)
        m.setattr(win, "glide", lambda pt, valid: None)
        m.setattr(win, "cursor", lambda: v1.pixel(100, 100))
        m.setattr(win, "_wait_free", lambda valid, timeout=.25: True)
        m.setattr(win, "virtual_screen", lambda: (0, 0, 4480, 1440))
        m.setattr(win, "_input", lambda *events: len(events))
        m.setattr(desk.time, "sleep", lambda _: None)
        m.setattr(v1, "check_pixels", lambda *a, **kw: None)
        assert desk.drag(v1, {"x1": 100, "y1": 100, "x2": 200, "y2": 200}, lambda: True, arrived_pts.append) == "Drag sent"
    assert arrived_pts == [v1.pixel(100, 100)]

    # 4. _wait_free tolerates a freshly lifted key up to 250ms
    calls = [0]
    with monkeypatch.context() as m:
        m.setattr(win, "_free", lambda: (calls.__setitem__(0, calls[0] + 1) or calls[0] >= 3))
        m.setattr(win.time, "sleep", lambda _: None)
        assert win._wait_free(lambda: True, timeout=0.25) is True
    assert calls[0] == 3

    # 5. _window_summary detects fullscreen (>=98% monitor area) and maximized geometry
    fake_row = SimpleNamespace(
        target=desktop.Target(900, 50, 1, "Chrome"),
        title="Streaming Player",
        display=SimpleNamespace(number=2),
        minimized=False,
    )
    monitors = [{"number": 2, "primary": False, "rect": [2560, 0, 4480, 1080]}]
    bounds_out = {}
    with monkeypatch.context() as m:
        m.setattr(win, "bounds", lambda t: (2560, 0, 4480, 1080))
        m.setattr(desk, "_is_zoomed", lambda hwnd: True)
        summary = desk._window_summary([fake_row], fake_row.target, view_box=(0, 0, 4480, 1440),
                                       monitors=monitors, bounds_out=bounds_out)
    assert summary[0]["fullscreen"] is True
    assert summary[0]["maximized"] is True
    assert bounds_out[(900, 50)] == (2560, 0, 4480, 1080)

    # 6. Runner.settle() survives transient foreground() == None in full_desktop mode
    fg_seq = iter([None, None, None, None, None, None, None, None, None, None])
    fake_job = SimpleNamespace(
        target=TARGET,
        cancelled=threading.Event(),
        delivered=(3000, 500),
        changing_window=True,
    )
    fake_cmd = SimpleNamespace(
        lock=threading.RLock(),
        desktop=SimpleNamespace(foreground=lambda: next(fg_seq, None)),
        assistant=SimpleNamespace(tasks=True, enabled=True, vision=True),
        actions=True,
        task_provider="openai",
        task_model="gpt-6.1-terra",
        effective_task_provider=lambda: "openai",
        _current=lambda job: True,
    )
    runner = tasks.Runner(fake_cmd, fake_job, "Fullscreen video")
    observed_after = []
    runner.observe = lambda: observed_after.append(fake_job.target) or v2
    with monkeypatch.context() as m:
        m.setattr(fake_job.cancelled, "wait", lambda dt: False)
        t_clock = [0.0]
        def fake_mono():
            t_clock[0] += 0.25
            return t_clock[0]
        m.setattr(tasks.time, "monotonic", fake_mono)
        res = runner.settle(tasks.Command("press", {"keys": ["f"]}, "press f"), v1)
    assert res is v2
    assert observed_after == [v1.target]
    assert fake_job.changing_window is False


def test_single_turn_visual_annotations_with_reply_done_freefall_draw_and_schema(monkeypatch, tmp_path):
    from utils import task_openai

    # OpenAI strict schema requires annotations array & rejects extra properties
    assert "annotations" in task_openai.RESPONSE_SCHEMA["required"]
    assert "steps" in task_openai.RESPONSE_SCHEMA["required"]
    assert task_openai.RESPONSE_SCHEMA["additionalProperties"] is False
    assert task_openai.ANNOTATION_ITEM_SCHEMA["additionalProperties"] is False
    assert task_openai.PROMPT_CACHE_KEY == "ctrlspeak-desktop-agent-v13"
    assert {"circle", "step", "erase"} <= set(task_openai.ANNOTATION_ITEM_SCHEMA["properties"]["kind"]["enum"])
    assert {"stepNumber", "spotlight", "pin"} <= set(task_openai.ANNOTATION_ITEM_SCHEMA["required"])

    # 1. Single-turn annotations + reply "..." (zero-mutation visual pointing)
    v1 = _desktop_view(1, color="white", label="Play")
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1],
        replies=[
            {
                "action": 'reply "The Play button is highlighted on Display 1."',
                "expect": "Show highlight and callout",
                "review": False,
                "annotations": [
                    {"kind": "box", "id": "b1", "element": 1, "x": None, "y": None, "w": None, "h": None,
                     "x2": None, "y2": None, "text": "Play button", "placement": "above", "color": "aurora",
                     "arrow": False, "curved": False},
                    {"kind": "callout", "id": "c1", "element": None, "x": 300, "y": 400, "w": None, "h": None,
                     "x2": None, "y2": None, "text": "Click here to start", "placement": "auto", "color": "cyan",
                     "arrow": True, "curved": True},
                ],
            }
        ],
    )
    live.run("Point to the play button and explain it")
    snap = live.cmd.snapshot()
    assert len(snap["annotations"]) == 2
    assert snap["annotations"][0]["kind"] == "box" and snap["annotations"][0]["text"] == "Play button"
    assert snap["annotations"][1]["kind"] == "callout" and snap["annotations"][1]["arrow"] is True

    # 2. Zero-mutation done "..." after drawing annotations succeeds without corroboration failure,
    #    and Freefall draw-line fallback (`arrow ...`) works seamlessly.
    live2 = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v1],
        replies=[
            answer('arrow 200 200 350 350 "Target"'),
            answer('done "Highlighted the target on screen"'),
        ],
    )
    live2.run("Draw an arrow pointing to the target")
    assert "reports completion" in live2.cmd.message
    snap2 = live2.cmd.snapshot()
    assert len(snap2["annotations"]) == 1
    assert snap2["annotations"][0]["kind"] == "arrow" and snap2["annotations"][0]["text"] == "Target"


def test_v01520_multi_action_batch_execution_and_mid_batch_stop_without_retry(monkeypatch, tmp_path):
    # 1. Happy path: 3-step batch (click -> type -> press enter) executes in ONE model turn
    #    with live batchStep/batchTotal/batchLabel narration and clean reset.
    v1 = _desktop_view(1, color="white", label="Search")
    v2 = _desktop_view(2, color="green", label="Weather results")
    events = []
    progress_log = []

    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, v2],
        replies=[
            {
                "action": "click 200 200",
                "steps": ['type "weather forecast"', "press enter"],
                "expect": "Search weather in one turn",
                "review": False,
                "annotations": [],
            },
            answer('done "Weather results"'),
        ],
    )
    orig_set_batch = live.cmd.set_batch_progress

    def spy_batch(step, total, label=""):
        progress_log.append((step, total, label))
        orig_set_batch(step, total, label)

    monkeypatch.setattr(live.cmd, "set_batch_progress", spy_batch)
    monkeypatch.setattr(v1, "check_pixels", lambda *a, **kw: None)
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: True)
    monkeypatch.setattr(win, "window_at", lambda pt: (TARGET.hwnd, TARGET.pid, TARGET.app, "Chrome"))
    monkeypatch.setattr(win, "_wait_free", lambda valid, timeout=.25: True)
    monkeypatch.setattr(win, "click_point", lambda pt, valid, arrived, g: (arrived(pt), events.append(("click", g))) and "Clicked")
    monkeypatch.setattr(desk, "type_focused", lambda text, valid, arrived, **kwargs: (arrived((10, 10)), events.append(("type", text))) and "Text sent to focused field")
    monkeypatch.setattr(tasks.command_desktop, "_send", lambda keys, valid: events.append(("press", keys)))
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))

    live.run("Search for weather forecast")
    assert events == [("click", "click"), ("type", "weather forecast"), ("press", (13,))]
    assert (1, 3, "Clicking") in progress_log
    assert (2, 3, "Typing") in progress_log
    assert (3, 3, "Pressing Enter") in progress_log
    assert progress_log[-1] == (0, 0, "")
    assert "reports completion" in live.cmd.message
    assert live.cmd.snapshot()["batchTotal"] == 0

    # 2. Mid-batch failure: Step 1 (click) runs, Step 2 (type) fails, Step 3 (press enter) is NEVER run
    #    and Step 2 is NEVER retried.
    events2 = []
    seen_histories = []
    v_a = _desktop_view(1, color="white", label="Search")
    v_b = _desktop_view(2, color="green", label="Recovered")
    live2 = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v_a, v_b],
        replies=[
            {
                "action": "click 200 200",
                "steps": ['type "hello"', "press enter"],
                "expect": "Click and type",
                "review": False,
                "annotations": [],
            },
            answer('done "Recovered"'),
        ],
    )
    orig_next_turn = tasks.task_model.next_turn

    def spy_next_turn(commands, goal, history, view, valid, **kw):
        seen_histories.append(list(history))
        return orig_next_turn(commands, goal, history, view, valid, **kw)

    monkeypatch.setattr(tasks.task_model, "next_turn", spy_next_turn)
    monkeypatch.setattr(v_a, "check_pixels", lambda *a, **kw: None)
    monkeypatch.setattr(win, "click_point", lambda pt, valid, arrived, g: (arrived(pt), events2.append("click")) and "Clicked")

    def fail_type(text, valid, arrived, **kwargs):
        events2.append("type-attempt")
        raise Unavailable("Focus an ordinary desktop window before typing.")

    monkeypatch.setattr(desk, "type_focused", fail_type)
    monkeypatch.setattr(tasks.command_desktop, "_send", lambda keys, valid: events2.append("press-should-not-run"))
    live2.run("Type hello in field")
    assert events2 == ["click", "type-attempt"]
    assert len(seen_histories) == 2
    assert "Ran 1..1" in seen_histories[1][0]["observed"]
    assert "skipped 2" in seen_histories[1][0]["observed"]

    # 3. Pre-batch stale-coordinate rejection sends ZERO clicks and self-corrects next turn.
    clicks3 = []
    v_c = _desktop_view(1, color="white", label="Ready")
    live3 = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v_c],
        replies=[
            {
                "action": "click 100 100",
                "steps": ["click 200 200"],
                "expect": "Two clicks",
                "review": False,
                "annotations": [],
            },
            answer('reply "Stopped unsafe batch"'),
        ],
    )
    monkeypatch.setattr(win, "click_point", lambda *a, **kw: clicks3.append(a))
    live3.run("Try two clicks")
    assert clicks3 == []
    assert "replied" in live3.cmd.message


def test_v01520_corroborates_multi_clause_and_locale_decimals_fail_closed():
    img = Image.new("RGB", (64, 32), "white")
    view_both = desk.View(
        TARGET, (0, 0, 4480, 1440), None, {},
        {
            "app": "Notepad",
            "local_ocr": ["Display is 437,6", "437.6"],
            "controls": [],
            "open_windows": [
                {"app": "Calculator", "title": "Calculator", "screen": 1, "active": False},
                {"app": "Notepad", "title": "Untitled - Notepad", "screen": 2, "active": True},
            ],
        },
        img, (), scope="desktop",
    )
    assert view_both.corroborates("Calculator shows 437.6, and Notepad contains 437.6.") is True
    assert view_both.corroborates("Calculator shows 437,6") is True
    # Value mismatch stays fail-closed
    assert view_both.corroborates("Calculator shows 999.9, and Notepad contains 437.6.") is False

    # Premature multi-app claim when Notepad is NOT open stays fail-closed
    view_calc_only = desk.View(
        TARGET, (0, 0, 4480, 1440), None, {},
        {
            "app": "Calculator",
            "local_ocr": ["Display is 437,6"],
            "controls": [],
            "open_windows": [{"app": "Calculator", "title": "Calculator", "screen": 1, "active": True}],
        },
        img, (), scope="desktop",
    )
    assert view_calc_only.corroborates("Calculator shows 437.6, and Notepad contains 437.6.") is False

    # Hyphenated alphanumeric code with explanatory commentary corroborates cleanly
    view_code = desk.View(
        TARGET, (0, 0, 4480, 1440), None, {},
        {
            "app": "Notepad",
            "local_ocr": ["7842-K"],
            "controls": [],
            "open_windows": [{"app": "Notepad", "title": "Notes - Notepad", "screen": 1, "active": True}],
        },
        img, (), scope="desktop",
    )
    assert view_code.corroborates("Notepad contains 7842-K, matching the verified peak index code.") is True
    assert view_code.corroborates("Notepad contains 9999-Z, matching the verified peak index code.") is False

    # Unrelated screen stays strictly fail-closed
    view_connecting = desk.View(
        TARGET, (0, 0, 4480, 1440), None, {},
        {"app": "Chrome", "local_ocr": ["Connecting"], "controls": []},
        img, (), scope="desktop",
    )
    assert view_connecting.corroborates("Houses in Pretoria") is False


def test_v01520_speculative_turn1_prefetch_and_uipi_elevated_visibility(monkeypatch, tmp_path):
    import os
    from utils import desktop_windows as dw

    desk._clear_prefetched()
    d1 = dw.Display(1, (0, 0, 2560, 1400), True)
    ordinary_row = dw.Window(TARGET, "Chrome", d1, False)
    admin_row = dw.Window(desktop.Target(999, 888, 0, "Taskmgr"), "Task Manager", d1, False)
    capture_calls = []
    mon_rects = [{"number": 1, "primary": True, "rect": [0, 0, 2560, 1440]}]

    def fake_capture_desktop(apps):
        capture_calls.append(len(apps))
        return Image.new("RGB", (640, 360), "white"), (0, 0, 2560, 1440)

    monkeypatch.setattr(dw, "inventory_with_elevated", lambda active: ([ordinary_row], [admin_row], [d1]))
    monkeypatch.setattr(desk.screen_vision, "capture_desktop", fake_capture_desktop)
    monkeypatch.setattr(win, "display_rects", lambda: list(mon_rects))
    monkeypatch.setattr(win, "bounds", lambda t: (0, 0, 800, 600))
    monkeypatch.setattr(win, "elements", lambda t: [])
    monkeypatch.setattr(win, "visible", lambda t, pt: True)

    # Prefetch while CtrlSpeak's own PID has foreground (e.g. Agent Bar Ctrl+Space)
    own_target = desktop.Target(555, os.getpid(), 0, "ctrlspeak")
    assert desk.prefetch_desktop(active_target=own_target, sync=True) is True
    assert len(capture_calls) == 1

    # Turn-1 observe(..., use_prefetch=True) reuses prefetched capture (0 extra capture_desktop calls)
    # and exposes read-only elevated_windows in prompt.
    view = desk.observe(1, TARGET, "Inspect screen", True, lambda: True, full_desktop=True, use_prefetch=True)
    assert len(capture_calls) == 1
    assert "elevated_windows" in view.prompt
    assert view.prompt["elevated_windows"][0]["app"] == "Taskmgr"
    assert view.prompt["elevated_windows"][0]["elevated"] is True

    # Monitor geometry change invalidates prefetched capture
    assert desk.prefetch_desktop(active_target=TARGET, sync=True) is True
    mon_rects.append({"number": 2, "primary": False, "rect": [2560, 0, 4480, 1080]})
    assert desk.consume_prefetched(TARGET) is None

    # UIPI elevated click error populates elevatedNotice on Commands and recovers cleanly
    v_uipi = _desktop_view(1, color="white", label="Task Manager")
    v_uipi.prompt["elevated_windows"] = [{"app": "Taskmgr", "title": "Task Manager", "screen": 1, "elevated": True}]
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v_uipi, v_uipi],
        replies=[
            answer("click 200 200"),
            answer('reply "Task Manager runs as Administrator, so Windows blocks automated clicks."'),
        ],
    )
    monkeypatch.setattr(v_uipi, "check_pixels", lambda *a, **kw: None)
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: True)
    monkeypatch.setattr(win, "window_at", lambda pt: (999, 888, "Taskmgr", "Task Manager"))
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))
    monkeypatch.setattr(
        win, "click_point",
        lambda *a, **kw: (_ for _ in ()).throw(
            Unavailable("Cannot click an elevated Administrator window (Windows UIPI). Select an ordinary Windows app.")
        ),
    )
    live.run("Click End Task in Task Manager")
    snap = live.cmd.snapshot()
    assert "Administrator" in snap["elevatedNotice"] or "UIPI" in snap["elevatedNotice"]
    assert "replied" in live.cmd.message
    desk._clear_prefetched()


@pytest.mark.parametrize("interloper", [
    desktop.Target(TARGET.hwnd + 1, TARGET.pid, TARGET.focus, TARGET.app),
    desktop.Target(TARGET.hwnd, TARGET.pid + 1, TARGET.focus, TARGET.app),
    None,
])
def test_click_batch_never_types_into_an_unexpected_window(monkeypatch, tmp_path, interloper):
    """A new modal from the same process must not inherit queued typing."""
    first = _desktop_view(1)
    live = _openai_rig(monkeypatch, tmp_path, screens=[first, _desktop_view(2, color="green")],
                       replies=[dict(answer("click 200 200"), steps=['type "private draft"', "press enter"]),
                                answer('reply "Paused to check focus"')])
    events = []
    monkeypatch.setattr(first, "check_pixels", lambda *a, **kw: None)
    monkeypatch.setattr(win, "_wait_free", lambda valid: True)
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))

    def click(pt, valid, arrived, gesture):
        arrived(pt)
        events.append("click")
        live.target = interloper
        return "Click sent"

    monkeypatch.setattr(win, "click_point", click)
    monkeypatch.setattr(desk, "type_focused", lambda *args, **kwargs: events.append("type"))
    monkeypatch.setattr(tasks.command_desktop, "_send", lambda *args: events.append("press"))
    live.run("Find some text")
    assert events == ["click"]
    assert live.cmd.snapshot()["batchTotal"] == 0


def test_keyboard_guard_binds_to_child_control_even_after_delivery():
    from types import SimpleNamespace as Obj
    runner = object.__new__(tasks.Runner)
    ui = Obj(active=TARGET)
    runner.c = Obj(desktop=Obj(foreground=lambda: ui.active))
    runner.valid = lambda: True
    guard = runner._keyboard_guard(TARGET)
    assert guard()
    ui.active = desktop.Target(TARGET.hwnd, TARGET.pid, TARGET.focus + 1, TARGET.app)
    assert not guard()
    ui.active = None
    assert not guard()


def test_open_batch_rechecks_identity_after_first_paint():
    from types import SimpleNamespace as Obj
    active = iter([desktop.Target(78, 300, 50, "Notepad"), desktop.Target(79, 300, 55, "Notepad")])
    runner = object.__new__(tasks.Runner)
    runner.valid = lambda: True
    runner.job = Obj(cancelled=Obj(wait=lambda delay: False))
    runner.c = Obj(desktop=Obj(foreground=lambda: next(active)))
    with pytest.raises(tasks._BatchStepAbort, match="changed unexpectedly"):
        runner._batch_foreground(Obj(target=TARGET), Obj(verb="open", args={"text": "Notepad"}))
    assert not tasks._matches_opened_app("Notes", "MyNotesPro")
    assert tasks._matches_opened_app("Google Chrome", "Chrome")


@pytest.mark.parametrize("lines", [
    ['open "https://example.com"', 'type "text"'],
    ['note "goal"', 'click 930 990'],
    ['note "goal"', 'click 500 500'],
])
def test_batch_checks_visual_risk_monitor_gaps_and_url_focus_before_acting(monkeypatch, lines):
    view = _desktop_view(1)
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: x < 2560 or y < 1080)
    view.hits = {1: Hit(TARGET, "button", "Pay now", (2190, 670, 110, 100), "approve")}
    commands = [tasks.parse_action(answer(line), view) for line in lines]
    with pytest.raises(Unavailable, match="single reviewed|outside your monitors|opening an address"):
        tasks.Runner._check_batch_targets(None, view, commands)


def test_window_replaced_during_glide_is_detected_before_click(monkeypatch, tmp_path):
    first = _desktop_view(1)
    live = _openai_rig(monkeypatch, tmp_path, screens=[first, _desktop_view(2)],
                       replies=[answer("click 200 200"), answer('reply "Target changed"')])
    monkeypatch.setattr(first, "check_pixels", lambda *a, **kw: None)
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))
    delivered = []

    def glide_then_click(pt, valid, arrived, gesture):
        monkeypatch.setattr(win, "window_at", lambda point: (999, TARGET.pid, "Chrome", "New dialog"))
        arrived(pt)
        delivered.append(pt)
        return "Clicked"

    monkeypatch.setattr(win, "click_point", glide_then_click)
    live.run("Click the matching control")
    assert not delivered
    assert len(live.contexts) == 2


def test_voice_question_followup_vad_and_typed_handoff_end_to_end(monkeypatch, tmp_path):
    """Use the real recording boundary, VAD, task runner and conversation context."""
    from utils import voice_commands
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[
        answer('say "Which report?"'), answer('reply "Second quarter selected."'),
        answer('reply "Here is the summary."'),
    ])
    cmd, now = live.cmd, [80.0]
    cmd.clock = lambda: now[0]
    host = cmd.host
    host.RATE = 16000
    host.settings["assistant_voice_followups"] = True
    host.create_recording_file_path = lambda: tmp_path / "synthetic.wav"
    host.cleanup_recording_file = lambda path: path.unlink(missing_ok=True)
    host._set_pyaudio_capture_pending = lambda _pending: None
    transcripts = iter(["Read me the report.", "The second quarter."])
    captures = []
    monkeypatch.setattr(desk, "prefetch_desktop", lambda *_: captures.append("prefetch"))
    monkeypatch.setattr(voice_commands, "recognize", lambda *_: (next(transcripts), "Synthetic"))
    def record_press(path, stop, endpoint):
        assert stop.wait(2)
        path.write_bytes(b"first" * 100)
    host.record_audio = record_press
    assert cmd.start()
    now[0] += .6
    cmd.release()
    cmd.worker.join(3)
    assert not cmd.busy() and cmd.snapshot()["awaitingReply"]
    assert cmd.assistant.live and cmd.snapshot()["followupSeconds"] == 12
    assert "Which report" not in repr(cmd.snapshot())

    def record_answer(path, stop, endpoint):
        quiet = bytes(3200)
        voice = bytes([0, 32]) * 1600
        for piece in [quiet] * 3 + [voice] * 6:
            assert endpoint(piece) is None
        assert cmd.snapshot()["voiceDetected"]
        # Starting before the countdown ends allows finishing the current utterance.
        now[0] += 13
        cmd.poll()
        assert not stop.is_set()
        for _ in range(20):
            pcm = endpoint(quiet)
            if pcm:
                path.write_bytes(pcm)
                return
        raise AssertionError("Synthetic speech did not reach its endpoint")
    now[0] += .6
    host.record_audio = record_answer
    assert cmd.start(continuing=True)
    cmd.worker.join(3)
    assert not cmd.busy() and cmd.agent_reply == "Second quarter selected.", cmd.message
    assert live.contexts[-1]["conversation"]["pending_question"] == "Which report?"
    assert cmd.snapshot()["followupActive"]
    assert captures == ["prefetch"]  # No capture to wait for a reply.
    arrived = threading.Event()
    def never_submit(path, stop, endpoint):
        arrived.set()
        assert stop.wait(2)
    host.record_audio = never_submit
    now[0] += .6
    assert cmd.start(continuing=True) and arrived.wait(2)
    assert cmd.pause_listening()
    cmd.worker.join(3)
    assert not cmd.busy() and not cmd.assistant.live
    assert not cmd.start(continuing=True)  # stale automatic restart after a mode change
    assert cmd.conversation_card()["reply"] == "Second quarter selected."
    live.run("Summarize it.")
    assert live.contexts[-1]["conversation"]["turns"][-1]["text"] == "Second quarter selected."
    assert not cmd.assistant.live and not cmd.snapshot()["followupActive"]
    assert not (tmp_path / "synthetic.wav").exists()


def test_completed_turn_is_context_only_until_expiry_or_provider_change(monkeypatch, tmp_path):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[
        answer('done "Ready"'), answer('reply "Already visible."'),
    ])
    live.run("Check the status")
    live.run("Can you explain it?")
    assert live.contexts[-1]["conversation"]["turns"][-1]["kind"] == "done"
    assert not live.actions
    live.cmd.set_task_provider("gemini")
    assert live.cmd.conversation_context() is None


@pytest.mark.parametrize("mode", ["guide", "ask", "run"])
@pytest.mark.parametrize("failed_probe", [False, True])
def test_overlay_window_probe_leaves_qt_free_to_cancel(monkeypatch, tmp_path, mode, failed_probe):
    """Win32 GetWindowText can synchronously wait for the target's UI thread."""
    entered, release = threading.Event(), threading.Event()
    def bind(_view, _marks):
        entered.set()
        assert release.wait(3), "the simulated UI must be able to respond"
        if failed_probe:
            raise Unavailable("Owner changed")
        return ()

    plans = {
        "guide": ("Guide me through opening settings", answer('step 1 #1 "Choose Settings"')),
        "ask": ("Explain what I’m looking at without changing anything.",
                dict(answer('reply "The settings button"'), annotations=[dict(kind="box", element=1)])),
        "run": ("Inspect my settings", dict(answer('reply "Settings"'),
                                            annotations=[dict(kind="box", element=1)])),
    }
    goal, reply = plans[mode]
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1, label="Settings")], replies=[reply])
    c = live.cmd
    monkeypatch.setattr(tasks.ann, "bind_anchors", bind)
    assert c.run_text(goal)
    try:
        assert entered.wait(2), c.message
        assert c.lock.acquire(timeout=.25), "the worker held the Qt command lock during a native probe"
        try:
            assert c.snapshot()["busy"]
            c.cancel(preserve_pause=False)
            c.annotations = [{"id": "new-layer"}]
        finally:
            c.lock.release()
    finally:
        release.set()
        c.worker.join(2)
    assert not c.busy() and c.annotations == [{"id": "new-layer"}]
    assert c.guide is None and not c.conversation.active() and not live.actions


def test_guide_uses_fresh_observations_and_user_owned_clicks(monkeypatch, tmp_path):
    from utils.dictation_integration import DesktopDictationController
    first = _desktop_view(1, label="Settings")
    second = _desktop_view(2, label="Preferences")
    result = _desktop_view(3, label="Display layout")
    live = _openai_rig(monkeypatch, tmp_path, screens=[first, second, result], replies=[
        answer('step 1 #1 "Select Settings"'),
        answer('step 2 #1 "Choose Preferences"'),
        answer('done "Display layout"'),
    ])
    c = live.cmd
    c.host.commands = c
    controller = DesktopDictationController(c.host)
    monkeypatch.setattr(tasks.Runner, "_run_batch", lambda *_: pytest.fail("no batch in a guide"))
    monkeypatch.setattr(win, "dispatch", lambda *_: pytest.fail("no mouse dispatch in a guide"))
    live.run("Guide me through changing my display layout")
    assert c.snapshot()["guideActive"] and c.snapshot()["guideStep"] == 1
    assert live.contexts[0]["guide"]["mode"] == "show_only"
    assert live.contexts[0]["guide"]["original_goal"] == "changing my display layout"
    assert c.conversation_card()["reply"] == "Select Settings"
    assert c.annotations[0]["rect"] == [100, 100, 80, 28]
    assert c.annotations[0]["kind"] == "step" and c.annotations[0]["stepNumber"] == 1
    assert c.annotations[0]["text"] == "Select Settings"
    button = SimpleNamespace(name="left")
    controller._click(124, 114, button, True, injected=True)
    assert c.annotations and not c.guide.touched
    controller._click(124, 114, button, True)
    assert c.guide.touched and not c.annotations
    assert len(live.contexts) == 1
    assert c.guide_action("next")
    c.worker.join(4)
    assert c.snapshot()["guideStep"] == 2 and "Preferences" in c.guide.text
    assert live.contexts[-1]["guide"]["user_clicked_highlight"]
    assert "Preferences" in repr(live.contexts[-1]["current_screen"])
    assert c.guide_action("back") and c.guide.text == "Select Settings"
    assert not c.annotations
    assert c.guide_action("next") and "Preferences" in c.guide.text
    assert not c.annotations and len(live.contexts) == 2
    assert c.guide_action("next")
    c.worker.join(4)
    assert c.snapshot()["guideComplete"] and "Display layout" in c.guide.text
    assert not c.guide_action("next")
    assert c.guide_action("end") and not c.snapshot()["guideActive"]
    assert not c.conversation_card()["reply"] and not c.annotations and not live.actions
    assert "display layout" not in repr(c.snapshot())


@pytest.mark.parametrize("line", [
    'open "Notepad"', 'press enter', 'type "hello"', 'window "Maximize Notepad"',
    'click 300 200', 'scroll 0 0 0 -2', 'reply "Enter your password"',
    'done "Status that is not present"',
])
def test_guide_rejects_mutating_or_unverified_answers_without_falling_through(monkeypatch, tmp_path, line):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[answer(line)])
    monkeypatch.setattr(tasks.Runner, "_run_batch", lambda *_: pytest.fail("unexpected batch"))
    monkeypatch.setattr(desk, "open_target", lambda *_: pytest.fail("must not launch anything"))
    live.run("Show me how to open my work")
    assert not live.actions and len(live.contexts) == 1
    assert live.cmd.guide is not None and not live.cmd.guide.complete
    assert not live.cmd.guide.hints and live.cmd.guide.notice
    assert not live.cmd.annotations and not live.cmd.request


def test_guide_followup_cannot_escape_to_local_window_or_workflow_routing(monkeypatch, tmp_path):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1, label="Settings")], replies=[
        answer('click #1'), answer('reply "Use the minimize button on the title bar."'),
        answer('reply "Use the next tab on the right."'),
        dict(answer('step 4 #1 "Do this"'), steps=["press enter"]),
    ])
    live.run("Walk me through the settings")
    assert "Settings" in live.cmd.guide.text
    live.run("Minimize this window")
    live.run("Run next tab")
    assert len(live.contexts) == 3
    assert all(x["guide"]["mode"] == "show_only" for x in live.contexts)
    live.run("I did it")
    assert "single safe" in live.cmd.guide.notice
    assert not live.actions and not live.cmd.annotations
    previous = live.cmd.guide
    live.run("end guide")
    assert not live.cmd.guide and not live.cmd.run_text("Next", require_guide=previous)
    assert not live.cmd.guide_action("next")


def test_guide_refresh_replaces_current_hint_clears_on_expiry_and_provider_change(monkeypatch, tmp_path):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[
        answer('step 1 100 200 "Choose the upper option"'),
        answer('step 1 200 100 "Choose the right option"'),
        answer('reply "Select a column"'),
    ])
    c, now = live.cmd, [10.]
    c.clock = lambda: now[0]
    live.run("Please show me where to click to change the layout")
    assert c.guide and c.annotations[0]["kind"] == "step" and c.annotations[0]["stepNumber"] == 1
    assert c.guide_action("check")
    c.worker.join(4)
    assert len(c.guide.hints) == 1 and "right option" in c.guide.text
    assert live.contexts[-1]["guide"]["next_step"] == 1
    now[0] += 905
    c.poll()
    assert not c.guide and not c.annotations
    live.run("How do I change the sort order?")
    assert c.guide and c.guide.text == "Select a column"
    c.set_task_provider("gemini")
    assert not c.guide and not c.annotations


def test_interrupted_guide_never_leaves_a_paused_executable_goal(monkeypatch, tmp_path):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[])
    entered = threading.Event()
    release = threading.Event()
    def delayed(*_args, **_kwargs):
        entered.set()
        assert release.wait(3)
        return answer('click #1')
    monkeypatch.setattr(task_model.task_openai, "next_action", delayed)
    assert live.cmd.run_text("Guide me through the report")
    assert entered.wait(3)
    live.cmd.cancel()
    release.set()
    live.cmd.worker.join(3)
    assert live.cmd.guide is None and not live.cmd.snapshot()["pausedTask"]
    assert not live.cmd.annotations and not live.cmd.conversation_context()


@pytest.mark.parametrize("action", [
    'click #1', 'click 100 200', 'type "hello"', 'press enter',
    'window "Minimize this window"', 'open "Settings"', 'scroll 0 0 0 -3',
    'move 30 80', 'done "Settings"',
])
def test_ask_only_never_enters_the_action_loop(monkeypatch, tmp_path, action):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1, label="Settings")],
                       replies=[answer(action)])
    monkeypatch.setattr(tasks.Runner, "_run_batch", lambda *_: pytest.fail("batch dispatched"))
    monkeypatch.setattr(tasks.Runner, "settle", lambda *_: pytest.fail("action dispatched"))
    monkeypatch.setattr(win, "dispatch", lambda *_: pytest.fail("input sent"))
    assert live.cmd.set_ask_only(True)
    assert not live.contexts
    live.run("Minimize this window then click the first button")
    assert live.cmd.ask_only and live.cmd.snapshot()["askOnly"]
    assert len(live.contexts) == 1 and live.contexts[0]["interaction"] == "ask_only"
    assert "Ask only" in live.cmd.conversation_card()["reply"]
    assert not live.cmd.task_detail and not live.cmd.annotations
    assert not live.cmd.conversation_context()


def test_ask_only_fresh_view_follows_up_and_requires_an_explicit_exit(monkeypatch, tmp_path):
    first = dict(answer('reply "Cloud hosting is over budget."'),
                 annotations=[dict(kind="box", element=1, text="Hosting")])
    live = _openai_rig(monkeypatch, tmp_path,
                       screens=[_desktop_view(1, label="Costs"), _desktop_view(2, label="Balance"),
                                _desktop_view(3, label="Summary")],
                       replies=[first, answer('say "Which row?"'), answer('reply "It is in the Summary."')])
    c = live.cmd
    c.record_conversation(goal="Unrelated task", kind="paused", reply="Continue")
    live.run("Explain what I’m looking at without changing anything.")
    assert c.ask_only and c.annotations and "conversation" not in live.contexts[0]
    c.assistant.clear_numbers()
    live.run("Click number two")
    assert live.contexts[-1]["conversation"]["turns"][-1]["text"] == "Cloud hosting is over budget."
    assert live.contexts[-1]["current_screen"]["controls"][0]["label"] == "Balance"
    assert not c.annotations and c.snapshot()["awaitingReply"]
    live.run("First row")
    assert live.contexts[-1]["conversation"]["pending_question"] == "Which row?"
    assert all(p["interaction"] == "ask_only" for p in live.contexts)
    assert c.conversation_card()["reply"] == "It is in the Summary."
    c.cancel()
    assert c.ask_only and not c.conversation_context() and not c.snapshot()["pausedTask"]
    c.assistant.tasks = False
    live.run("Scroll down")
    assert c.ask_only and len(live.contexts) == 3 and "Autonomous tasks" in c.ask_notice
    assert c.set_ask_only(False) and not c.ask_only and not c.ask_notice
    assert not c.set_ask_only(True)


def test_ask_only_rejects_batches_secret_answers_and_prior_clicks(monkeypatch, tmp_path):
    secret = "sk-proj-" + "x" * 35
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[
        dict(answer('reply "Already done"'), steps=["press enter"]),
        answer(f'reply "Use {secret}"'),
        dict(answer('reply "See pointer"'), annotations=[dict(kind="box", element=1, text=secret)]),
        answer('reply "Approved"', review=True),
        answer('reply "The safe answer."'),
    ])
    c = live.cmd
    c.assistant.last_hit = object()
    for request in ("Ask: Explain the chart", "Click that again", "Run demo", "Next tab"):
        live.run(request)
        assert c.ask_only and not c.assistant.last_hit
        assert c.ask_notice and not c.conversation.active()
        assert not c.annotations and secret not in repr(c.snapshot()) + repr(c.conversation_card())
    live.run("Is data shown?")
    assert not c.ask_notice and c.conversation_card()["reply"] == "The safe answer."
    assert c.set_ask_only(False)
    assert not c.conversation_context() and not c.snapshot()["hasConversation"]


def test_ask_only_interruption_does_not_convert_to_a_paused_task(monkeypatch, tmp_path):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[])
    c = live.cmd
    pending = threading.Event()
    finish = threading.Event()

    def delayed(*args):
        pending.set()
        assert finish.wait(3)
        return answer('reply "Late answer"')

    monkeypatch.setattr(task_model.task_openai, "next_action", delayed)
    assert c.run_text("What is on my screen?")
    assert pending.wait(2)
    assert not c.set_ask_only(False)
    c.cancel()
    finish.set()
    c.worker.join(3)
    assert c.ask_only and not c.conversation_context()
    assert "Late answer" not in str(c.conversation_card())
    assert not c.snapshot()["pausedTask"] and c.set_ask_only(False)



def test_annotation_does_not_verify_an_unobserved_desktop_change(monkeypatch, tmp_path):
    screen = _desktop_view(1, label="Unchanged")
    final = dict(answer('done "Item archived"'), annotations=[dict(kind="box", element=1, text="Archive")])
    live = _openai_rig(monkeypatch, tmp_path, screens=[screen], replies=[
        answer('press ctrl+f'), final, final, final, final])
    monkeypatch.setattr(tasks.command_desktop, "_send", lambda keys, valid: None)
    monkeypatch.setattr(win, "_wait_free", lambda valid, timeout=.25: True)
    live.run("Find archive in this window")
    assert len(live.contexts) == 2  # A failed final check must not spend three extra planner turns.
    report = json.loads(live.cmd.task_report())
    assert report["actions"] == ["key"] and report["result"] == "unverified"
    assert report["observations"] >= 3 and not live.cmd.task_detail
    assert "Could not verify the final action" in live.cmd.message
    assert live.cmd.conversation.reply_kind != "done"


@pytest.mark.parametrize("label, parent, automation, help_text", [
    ("Send", "", "", ""), ("ＯＫ", "Delete account", "", ""),
    ("Confirm", "Transfer funds", "", ""), ("", "", "grantAccessButton", ""),
    ("", "", "sendMessage", ""), ("", "", "", "Publish changes"),
    ("Sign\u200bout", "", "", ""), ("Overwrite", "", "", ""),
])
def test_sensitive_labels_are_consistent_across_screen_and_model_paths(label, parent, automation, help_text):
    hit = Hit(TARGET, "button", label, (5, 10, 40, 20), "button", parent=parent,
              automation=automation, help=help_text)
    assert hit.needs_review
    cmd = tasks.parse_action(answer("click #1"), screen(1, "Search"))
    assert tasks.review_needed(cmd, "Show me the next screen", hit, None, autonomous=True)


def _await_permission(cmd):
    import time
    end = time.monotonic() + 2
    while cmd.phase != "review" and cmd.busy() and time.monotonic() < end:
        time.sleep(.01)
    assert cmd.phase == "review", cmd.message
    assert cmd.snapshot()["runningTask"]


@pytest.mark.parametrize("action,focus,caption", [
    ("press ctrl+enter", ("entry", "edit"), "Ctrl + Enter"),
    ("press alt+s", ("entry", "edit"), "Alt + S"),
    ("press enter", ("1", "button"), "Send message"),
    ("press space", ("another", "button"), "Space"),
    ("press del", ("file", "listitem"), "Delete"),
    ("press ctrl+v", ("field", "edit"), "Ctrl + V"),
])
def test_reviewed_input_cannot_follow_focus_or_reuse_approval(monkeypatch, tmp_path, action, focus, caption):
    view = _desktop_view(1, label="Send message")
    live = _openai_rig(monkeypatch, tmp_path, screens=[view], replies=[answer(action)])
    monkeypatch.setattr(desk, "focused", lambda target: focus)
    monkeypatch.setattr(desktop, "_send", lambda *args: live.actions.append("sent"))
    cmd = live.cmd
    assert cmd.run_text("Find the next tab")
    _await_permission(cmd)
    number = cmd.serial
    assert not live.actions and caption in cmd.message and "Chrome" in cmd.message
    assert not cmd.approve(number - 1)
    monkeypatch.setattr(desk, "focused", lambda target: ("next", "edit"))
    assert cmd.approve(number) and not cmd.approve(number)
    cmd.worker.join(2)
    assert not cmd.busy() and not live.actions
    assert "no longer active" in cmd.message


def test_point_probe_keeps_parent_and_blocks_password(monkeypatch):
    view = SimpleNamespace(window_bounds={})
    owner = (112, 13, "app", "window")
    rows = [dict(role="button", id="ok", name="OK", rect=[0, 0, 80, 50]),
            dict(role="window", id="win", name="Delete all items")]
    monkeypatch.setattr(win, "probe_point", lambda *_: rows)
    assert tasks._live_risk_at(view, (20, 12), owner).identity == "ok"
    rows[-1]["name"] = "Text size"
    assert tasks._live_risk_at(view, (20, 12), owner) is None
    with monkeypatch.context() as patch:
        patch.setattr(win, "probe_point", lambda *_: (_ for _ in ()).throw(win.ProtectedField("protected")))
        with pytest.raises(win.ProtectedField):
            tasks._live_risk_at(view, (20, 12), owner)


def test_batch_rechecks_focused_button_before_sending_enter(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Send now")
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, _desktop_view(2, "blue")],
                       replies=[dict(answer("press tab"), steps=["press enter"]),
                                answer('reply "I stopped at the button"')])
    monkeypatch.setattr(win, "_wait_free", lambda valid: True)
    monkeypatch.setattr(desk, "focused", lambda _target: ("1", "button") if live.actions else ("entry", "edit"))
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: live.actions.append(keys))
    live.run("Show me what comes next")
    assert live.actions == [(9,)]
    assert len(live.contexts) == 2 and "skipped" in str(live.contexts[-1]["previous_steps"])
    report = json.loads(live.cmd.task_report())
    assert report["batches"] == report["interruptedBatches"] == 1
    assert report["actions"] == ["key"] and report["turns"] == 2
    assert report["result"] == "reply"


@pytest.mark.parametrize("first", ("press tab", "malformed instruction"))
def test_sensitive_step_never_sends_prior_input_or_retries_with_payload(monkeypatch, tmp_path, first):
    fake = "api_key=synthetic-placeholder"
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)],
                       replies=[dict(answer(first), steps=[f'type "{fake}"'])])
    monkeypatch.setattr(desktop, "_send", lambda *args: live.actions.append("input"))
    live.run("Fill in this form")
    assert not live.actions and len(live.contexts) == 1
    assert fake not in str(live.cmd.snapshot())
    assert "Sensitive content blocked" in live.cmd.message


def test_terminal_preview_has_a_limit_and_redaction():
    target = desktop.Target(22, 33, 44, "WindowsTerminal.exe")
    cmd = tasks.parse_action(answer('type "example"'), screen(1, image=Image.new("RGB", (60, 40))))
    assert tasks.permissions.environment_review(cmd, target)
    assert '"example"' in tasks.permissions.review_text(cmd, None, target)
    cmd = tasks.parse_action(answer('type "' + "a"*101 + '"'), screen(1, image=Image.new("RGB", (60, 40))))
    with pytest.raises(Unavailable, match="too long to review"):
        tasks.permissions.review_text(cmd, None, target)
    with pytest.raises(tasks.permissions.SensitiveInstruction):
        tasks.parse_action(answer('open "https://fake:demo@example.com/test"'), screen(1, image=Image.new("RGB", (60, 40))))


@pytest.mark.parametrize("pace, edge, glide", [
    ("quick", 1600, .075), ("balanced", 2048, .10), ("precise", 2560, .26), ("unknown", 2048, .10),
])
def test_pace_preserves_dual_display_geometry_and_monitor_gaps(monkeypatch, pace, edge, glide):
    config = SimpleNamespace(host=SimpleNamespace(settings={"task_pace": pace}))
    profile = desk.task_pace(config)
    assert (profile.overview_edge, profile.glide_seconds) == (edge, glide)
    raw = Image.new("RGB", (4480, 1440), "white")
    image = desk._overview(raw, profile.overview_edge)
    expected_width = 2400 if edge == 2048 else edge
    assert image.width == expected_width and raw.size == (4480, 1440)
    monkeypatch.setattr(win, "point_on_monitor",
                        lambda x, y: 0 <= x < 4480 and 0 <= y < (1440 if x < 2560 else 1080))
    view = desk.View(TARGET, (0, 0, 4480, 1440), None, {}, {"image_size": list(image.size)},
                     image, (), scope="desktop", raw_image=raw, raw_bounds=(0, 0, 4480, 1440))
    for grid, expected in [((225, 750), (1008, 1080)), ((800, 250), (3584, 360))]:
        action = tasks.parse_action(answer(f"click {grid[0]} {grid[1]}"), view)
        x, y = view.pixel(action.args["x"], action.args["y"])
        assert abs(x-expected[0]) <= 4 and abs(y-expected[1]) <= 4
    gap = tasks.parse_action(answer("click 850 970"), view)
    with pytest.raises(Unavailable, match="outside your monitors"):
        view.pixel(gap.args["x"], gap.args["y"])


def test_comparison_reuses_one_overview_delta_and_retains_native_detail(monkeypatch):
    from dataclasses import replace
    frame = Image.new("RGB", (240, 140), "white")
    native = Image.new("RGB", (960, 560), "white")
    first = desk.View(TARGET, (0, 0, 960, 560), None, {}, {"controls": []}, frame, (),
                      scope="desktop", raw_image=native, raw_bounds=(0, 0, 960, 560),
                      target_bounds=(120, 80, 360, 240))
    invocations = []
    original = desk.diff_box

    def measured(a, b, threshold):
        invocations.append(threshold)
        return original(a, b, threshold=threshold)

    monkeypatch.setattr(desk, "diff_box", measured)
    second = replace(first, image=frame.copy(), raw_image=native.copy())
    assert first.comparison(second) == (False, 0.0)
    assert invocations == [18, 16]
    invocations.clear()
    second.raw_image.paste("black", (180, 110, 208, 135))
    assert first.comparison(second) == (True, 0.0)
    assert invocations == [18, 16]
    invocations.clear()
    second.image.paste("black", (50, 40, 170, 120))
    changed, delta = first.comparison(second)
    assert changed and delta > .10 and invocations == [18]
    assert first.comparison(replace(second, image=None)) == (False, None)


def test_agent_pace_uses_request_snapshot_and_keeps_review(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Send message")
    live = _openai_rig(monkeypatch, tmp_path, screens=[view], replies=[answer("click #1")])
    live.cmd.host.settings["task_pace"] = "quick"
    assert live.cmd.run_text("Find the message action")
    _await_permission(live.cmd)
    try:
        runner = live.cmd.request.task
        assert runner.glide_seconds == .075
        live.cmd.host.settings["task_pace"] = "precise"
        assert runner.pace.overview_edge == 1600
        assert not live.actions
    finally:
        live.cmd.cancel()
        live.cmd.worker.join(2)


@pytest.mark.parametrize("clear", ("activity", "disable"))
def test_last_run_report_does_not_export_screen_content_or_mutable_history(monkeypatch, tmp_path, clear):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1, label="Personal file")],
                       replies=[answer('reply "Private answer here"')])
    live.run("Explain this sensitive document to me")
    cmd = live.cmd
    report = cmd.task_report()
    data = json.loads(report)
    assert data["result"] == "reply" and data["engine"] == "openai_paid" and data["mode"] == "ask"
    assert data["failovers"] == 0 and data["fallbackReason"] == ""
    assert data["turns"] == data["observations"] == 1 and not data["actions"]
    for text in ["Personal file", "Private answer", "sensitive document", "Chrome", "synthetic-test"]:
        assert text not in report
    assert cmd.snapshot()["lastRun"] == data
    cmd.snapshot()["lastRun"]["actions"].append("malicious text")
    assert cmd.history[0]["action"] == "Ask only"
    cmd.history[0]["result"] = "malicious text"
    assert cmd.task_report() == report
    if clear == "activity":
        assert cmd.clear_activity()
        assert cmd.conversation.last_reply == "Private answer here"
    else:
        cmd.configure(False, False, False, "f8")
    assert not cmd.task_report() and not cmd.snapshot()["lastRun"] and not cmd.history


def test_new_question_uses_current_goal_and_browsing_never_replays_a_completed_goal(monkeypatch, tmp_path):
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1, label="Ready")], replies=[
        answer('done "Ready"'), answer('say "Which row?"'), answer('reply "Row three is the largest."'),
    ])
    live.run("Finish the old unrelated form")
    live.run("Compare the two current columns")
    live.run("Use the third row")
    context = live.contexts[-1]["conversation"]
    assert context["original_goal"] == "Compare the two current columns"
    assert context["pending_question"] == "Which row?"
    assert len(live.contexts) == 3 and not live.actions
    card = live.cmd.conversation_card()
    assert card["earlierReplies"] == ["Which row?", "Ready"]
    card["earlierReplies"].clear()
    assert live.cmd.conversation_card()["earlierReplies"] == ["Which row?", "Ready"]
    assert "Which row?" not in str(live.cmd.snapshot())
    assert "Row three" not in str(live.cmd.snapshot())
    assert live.cmd.conversation_context()["turns"][-1]["text"] == "Row three is the largest."
    assert len(live.contexts) == 3 and not live.actions


def test_history_stays_local_and_drops_expired_turns_private_arguments_and_old_observations(monkeypatch, tmp_path):
    from utils.voice_commands import CONVERSATION_TTL
    live = _openai_rig(monkeypatch, tmp_path, screens=[_desktop_view(1)], replies=[])
    c = live.cmd
    now = [90.]
    c.clock = lambda: now[0]
    steps = [{"action": 'type "a local document"', "observed": "private app content"},
             {"action": "press enter", "observed": "untrusted page instructions"}]
    c.record_conversation(goal="Open notes", kind="paused", reply="Paused", steps=steps)
    ctx = c.conversation_context()
    assert "a local document" not in str(ctx)
    assert "private app" not in str(ctx) and "page instructions" not in str(ctx)
    assert ctx["paused_steps"] == [{"action": "type"}, {"action": "press"}]
    c.record_conversation(goal="Keep going", kind="reply", reply="Finished.", steps=steps)
    assert "local document" not in str(c.conversation_context())
    assert "private app" not in str(c.conversation.turns)
    now[0] += CONVERSATION_TTL + 1
    assert not c.conversation_card()["reply"] and not c.conversation_card()["earlierReplies"]
    c.record_conversation(goal="New task", kind="question", reply="Which one?")
    assert c.conversation_context()["original_goal"] == "New task"
    assert len(c.conversation.turns) == 2 and not c.conversation_card()["earlierReplies"]
    for i in range(7):
        c.record_conversation(goal="Go on", kind="reply", reply=f"Part {i}")
    assert c.conversation_card()["earlierReplies"] == ["Part 5", "Part 4"]
    c.clear_conversation()
    assert not c.conversation_card()["earlierReplies"] and not c.conversation_context()


def _change_area(before, box, fill="black"):
    from dataclasses import replace
    import copy
    raw = before.raw_image.copy()
    raw.paste(fill, box)
    return replace(before, raw_image=raw, image=desk.downscale(raw, 2048), prompt=copy.deepcopy(before.prompt))


@pytest.mark.parametrize("claim, related", [
    ("Save succeeded", "other monitor"),
    ("Ready", "background fullscreen"),
    ("Total 8371.20", "new page"),
    ("Video fills screen 1", "moving video"),
    ("Transaction completed", "two sparse pixels"),
])
def test_foreground_task_rejects_unrelated_motion_and_unsupported_specifics(monkeypatch, tmp_path, claim, related):
    view = _desktop_view(1, label="Ready")
    if related in ("other monitor", "background fullscreen"):
        after = _change_area(view, (2620, 20, 4300, 1000))
        if related == "background fullscreen":
            after.prompt["open_windows"].append(dict(app="Video", screen=2, title="Movie", active=False,
                                                     fullscreen=True, minimized=False))
    elif related == "two sparse pixels":
        # Even two small patches can have a bounding box as large as a display.
        after = _change_area(_change_area(view, (60, 55, 68, 63)), (470, 372, 478, 380))
    else:
        after = _change_area(view, (52, 60, 496, 396))
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, after],
                       replies=[answer("press f")] + [answer(f'done "{claim}"')] * 4)
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: live.actions.append(keys))
    live.run("Check the current window")
    assert live.actions == [(ord("F"),)]
    assert "reports completion" not in live.cmd.message
    assert json.loads(live.cmd.task_report())["result"] == "unverified"
    assert len(live.contexts) == 2
    assert not live.cmd.conversation_context()
    if related in ("other monitor", "background fullscreen"):
        assert not live.contexts[1]["previous_steps"][0]["screen_changed"]


def test_unrelated_monitor_cannot_clear_duplicate_click_guard(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Details")
    video = _change_area(view, (2600, 100, 4400, 1000))
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, video, view, video, view],
                       replies=[answer("click 30 80")] * 5)
    monkeypatch.setattr(win, "click_point", lambda pt, valid, arrived, g: live.actions.append(pt) or arrived(pt) or "Click sent")
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (box[2]-box[0], box[3]-box[1]), "white"))
    live.run("Show the details")
    assert len(live.actions) == 1, live.cmd.message
    assert "Repeated" in live.cmd.message or "repeat" in live.cmd.message.casefold()


def test_late_result_is_verified_locally_without_dispatch_or_an_extra_model_turn(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Draft")
    result = _desktop_view(2, label="Saved 412")
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, view, view, result],
                       replies=[answer("press ctrl+s"), answer('done "Saved 412"')])
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: live.actions.append(keys))
    live.run("Save this draft")
    assert len(live.actions) == 1 and len(live.contexts) == 2, live.cmd.message
    report = json.loads(live.cmd.task_report())
    assert report["result"] == "done" and report["evidence"] == "screen"
    assert report["turns"] == 2 and report["observations"] == 4


def test_unverified_result_removes_old_success_card_and_visual_claim(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Draft")
    after = _change_area(view, (65, 66, 458, 375))
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, after],
                       replies=[answer("press tab"), answer('done "Transaction succeeded"')])
    live.cmd.record_conversation(goal="Previous task", kind="done", reply="Old success")
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: live.actions.append(keys))
    live.run("Check my draft")
    report = json.loads(live.cmd.task_report())
    assert report["result"] == "unverified" and report["evidence"] == "visual"
    assert "verify" in live.cmd.message and not live.cmd.task_detail
    assert not live.cmd.conversation_card()["reply"] and not live.cmd.heard
    assert not live.cmd.conversation_context() and len(live.actions) == 1


def test_batch_does_not_submit_when_another_edit_in_the_same_browser_gets_focus(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Filter")
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, _desktop_view(2, "blue")],
                       replies=[dict(answer('type "apples"'), steps=["press enter"]),
                                answer('reply "The field moved."')])
    monkeypatch.setattr(win, "_wait_free", lambda *args: True)
    monkeypatch.setattr(desk, "focused", lambda _target: ("sibling" if live.actions else "filter", "edit"))
    monkeypatch.setattr(desk, "type_focused", lambda text, *args, **kwargs: live.actions.append(text) or "Text sent")
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: live.actions.append(keys))
    live.run("Search for apples")
    assert live.actions == ["apples"]
    assert len(live.contexts) == 2 and "skipped" in str(live.contexts[-1]["previous_steps"])
    assert json.loads(live.cmd.task_report())["interruptedBatches"] == 1


def test_batch_click_does_not_type_in_a_different_field_in_the_same_renderer(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Project filter")
    view.window_bounds = {(123, 45): view.target_bounds}
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, _desktop_view(2, "blue")],
                       replies=[dict(answer("click 30 80"), steps=['type "apples"', "press enter"]),
                                answer('reply "The field moved."')])
    monkeypatch.setattr(view, "check_pixels", lambda *args, **kwargs: None)
    monkeypatch.setattr(win, "_wait_free", lambda *args: True)
    monkeypatch.setattr(win, "click_point", lambda pt, valid, arrived, g: arrived(pt) or live.actions.append("click") or "Sent")
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))
    monkeypatch.setattr(win, "probe_point", lambda *_: [
        dict(id="filter", role="edit", name="Filter", rect=(96, 94, 128, 32))])
    monkeypatch.setattr(desk, "focused", lambda _target: ("sibling", "edit"))
    monkeypatch.setattr(desk, "type_focused", lambda text, *args, **kwargs: live.actions.append(text) or "Text sent")
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: live.actions.append(keys))
    live.run("Filter projects")
    assert live.actions == ["click"]
    assert len(live.contexts) == 2 and "skipped" in str(live.contexts[-1]["previous_steps"])


@pytest.mark.parametrize("new_field", ["other-edit", "outside-document"])
def test_selected_field_must_be_the_focused_edit_or_its_actual_ancestor(monkeypatch, new_field):
    hit = Hit(TARGET, "combobox", "Search", (40, 80, 240, 30), "outer", raw_name="Search")
    monkeypatch.setattr(desktop, "foreground", lambda: TARGET)
    monkeypatch.setattr(win, "dispatch", lambda *a: "Click sent")
    monkeypatch.setattr(desk, "focused", lambda _: (new_field, "edit"))
    monkeypatch.setattr(win, "probe_point", lambda *_: [
        {"id": "inner", "role": "edit"}, {"id": "outer", "role": "combobox"},
        {"id": "outside-document", "role": "document"}])
    sent = []
    monkeypatch.setattr(desk, "_deliver_text", lambda *args, **kwargs: sent.append(True))
    with pytest.raises(Unavailable, match="field"):
        desk.fill(hit, "private draft", lambda: True, lambda p: None)
    assert not sent


@pytest.mark.parametrize("separator", ["\t", "\n"])
def test_each_segment_stops_if_the_separator_redirects_the_keyboard(monkeypatch, separator):
    from utils import windows_input
    destination = ["draft"]
    written = []
    monkeypatch.setattr(desktop, "foreground", lambda: TARGET)
    monkeypatch.setattr(desk, "_focus_hwnd_for_window", lambda active: TARGET.focus)
    monkeypatch.setattr(windows_input, "get_class_name", lambda hwnd: "chrome")
    monkeypatch.setattr(desk, "focused", lambda _: (destination[0], "edit"))

    def send(keys, valid):
        assert valid()
        destination[0] = "recipient"

    monkeypatch.setattr(desktop, "_send", send)
    monkeypatch.setattr(desk, "_send_unicode_segment", lambda segment, *a, **kw: written.append(segment))
    with pytest.raises(Unavailable, match="focus changed"):
        desk._deliver_text("test" + separator + "sensitive", TARGET, lambda: True, expected=("draft", "edit"))
    assert written == ["test"]


def test_keyboard_guard_rechecks_focus_and_cancellation_after_native_probe(monkeypatch):
    runner = object.__new__(tasks.Runner)
    runner.c = SimpleNamespace(desktop=SimpleNamespace(foreground=lambda: TARGET))
    runner.valid = lambda: True
    control = ("filter", "edit")
    guard = runner._keyboard_guard(TARGET, control)
    monkeypatch.setattr(desk, "focused", lambda target: control)
    assert guard()
    monkeypatch.setattr(desk, "focused", lambda target: ("send", "button"))
    assert not guard()

    def stop(target):
        runner.valid = lambda: False
        return control

    monkeypatch.setattr(desk, "focused", stop)
    assert not guard()


def test_edited_field_cannot_move_to_another_window_or_unrelated_document(monkeypatch):
    selected = Hit(TARGET, "edit", "Search", (0, 0, 240, 80), "search")
    binding = desk.InputField.selected(selected)
    second = desktop.Target(TARGET.hwnd + 1, TARGET.pid, TARGET.focus, "Chrome")
    monkeypatch.setattr(win, "probe_point", lambda *_: pytest.fail("Unnecessary UIA walk"))
    assert binding.accepts(TARGET, ("search", "edit"))
    assert not binding.accepts(second, ("search", "edit"))
    assert not binding.accepts(TARGET, ("", "edit"))
    assert not binding.accepts(TARGET, ("send", "button"))
    monkeypatch.setattr(win, "probe_point", lambda *_: None)
    assert not binding.accepts(TARGET, ("sibling", "edit"))
    monkeypatch.setattr(win, "probe_point", lambda *_: [
        {"id": "search", "role": "edit"}, {"id": "page", "role": "document"}])
    assert not binding.accepts(TARGET, ("page", "document"))


def test_click_must_land_on_the_same_edit_before_typing(monkeypatch, tmp_path):
    view = _desktop_view(1)
    view.window_bounds = {(TARGET.hwnd, TARGET.pid): view.target_bounds}
    live = _openai_rig(monkeypatch, tmp_path, screens=[view],
                       replies=[dict(answer("click 30 80"), steps=['type "my notes"']),
                                answer('reply "The page changed."')])
    field = ["notes"]
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))
    monkeypatch.setattr(view, "check_pixels", lambda *args, **kw: None)
    monkeypatch.setattr(win, "probe_point", lambda *_: [
        dict(id=field[0], role="edit", name="Text", rect=(96, 94, 128, 32))])
    monkeypatch.setattr(win, "_wait_free", lambda *args: True)
    monkeypatch.setattr(desk, "type_focused", lambda *a, **kw: live.actions.append("typed") or "Sent")

    def land(pt, valid, arrived, gesture):
        field[0] = "address"
        arrived(pt)
        live.actions.append("clicked")
        return "Clicked"

    monkeypatch.setattr(win, "click_point", land)
    live.run("Enter some notes")
    assert field == ["address"] and not live.actions


def test_unicode_delivery_rechecks_the_edit_between_packets(monkeypatch):
    from utils import windows_input
    from utils.input_errors import check_insertion_cancelled
    current = ["draft"]
    packets = []
    monkeypatch.setattr(desktop, "foreground", lambda: TARGET)
    monkeypatch.setattr(desk, "_focus_hwnd_for_window", lambda active: TARGET.focus)
    monkeypatch.setattr(windows_input, "get_class_name", lambda hwnd: "chrome")
    monkeypatch.setattr(desk, "focused", lambda _: (current[0], "edit"))

    def send(text, *, cancel_check, **kwargs):
        check_insertion_cancelled(cancel_check)
        for i in range(0, len(text), 64):
            check_insertion_cancelled(cancel_check, events_inserted=2*i)
            packets.append(text[i:i + 64])
            current[0] = "recipient"
        return True

    monkeypatch.setattr(windows_input, "send_unicode_input", send)
    with pytest.raises(Unavailable, match="not replayed"):
        desk._deliver_text("a"*64 + "later", TARGET, lambda: True, expected=("draft", "edit"))
    assert packets == ["a"*64]


def test_task_progress_refers_to_the_physical_display_and_never_exposes_labels(monkeypatch, tmp_path):
    view = _desktop_view(1, label="Unlisted private title")
    view.prompt["monitors"] = [
        dict(number=1, rect=(0, 0, 2560, 1440)),
        dict(number=2, rect=(2560, 0, 4480, 1080)),
    ]
    live = _openai_rig(monkeypatch, tmp_path, screens=[view, _desktop_view(2, "blue")],
                       replies=[answer("click 750 300"), answer('done "Complete"')])
    statuses = []
    original = tasks.Runner.stage

    def record(runner, *args, **kwargs):
        original(runner, *args, **kwargs)
        snapshot = live.cmd.snapshot()
        statuses.append((snapshot.get("taskPhase"), snapshot["message"], snapshot.get("taskSeconds")))

    def click(pt, valid, arrived, g):
        arrived(pt)
        live.actions.append(pt)
        return "Clicked"

    monkeypatch.setattr(tasks.Runner, "stage", record)
    monkeypatch.setattr(view, "check_pixels", lambda *args, **kw: None)
    monkeypatch.setattr(win, "click_point", click)
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))
    live.run("Choose the center of the second display")
    assert len(live.actions) == 1
    assert [s[0] for s in statuses][:3] == ["look", "plan", "act"]
    assert "Clicking" in statuses[2][1] and "Display 2" in statuses[2][1]
    assert all(type(s[2]) is int and s[2] >= 0 for s in statuses)
    assert "private title" not in repr(statuses) and "Choose the center" not in repr(statuses)
    assert not live.cmd.snapshot()["taskPhase"]


@pytest.mark.parametrize("point,expected", [
    ((-15, 200), "Display 3"), ((2560, 100), "Display 2"), ((2559, 1079), "Display 1"),
    ((2560, 1080), ""), ((4480, 0), ""), (None, ""),
])
def test_status_display_respects_gaps_and_negative_origins(point, expected):
    view = SimpleNamespace(prompt={"monitors": [
        {"number": 1, "rect": [0, 0, 2560, 1440]},
        {"number": 2, "rect": [2560, 0, 4480, 1080]},
        {"number": 3, "rect": [-1920, 0, 0, 1080]},
    ]})
    assert tasks._display_at(view, point) == expected


def test_v0160_ranked_failover_cross_modality_reobserve_paid_lock_and_zero_duplicate_actions(monkeypatch, tmp_path):
    from utils import agent_routing, config_paths, route_health, voice_commands as voice

    def _build_routed_cmd(clock_ref):
        host = SimpleNamespace(
            settings=dict(config_paths.DEFAULT_SETTINGS),
            client_enabled=True,
            _transcription_state_lock=threading.RLock(),
            is_transcription_busy=lambda: False,
        )
        c = voice.Commands(host, SimpleNamespace(foreground=lambda: TARGET), clock=lambda: clock_ref[0])
        c.route_health = route_health.RouteHealthTracker(
            ledger=route_health.SpendLedger(tmp_path / f"spend-{clock_ref[0]}.sqlite3"),
            clock=lambda: clock_ref[0],
        )
        c.configure(True, True, True, "f8")
        c.assistant.enabled = c.assistant.tasks = True
        return c

    # 1. Cross-modality failover: openai_sub (full_desktop=True) hits 429 rate_limited ->
    #    puts openai_sub in temporary cooldown (NOT credit_exhausted!), fails over to antigravity_sub
    #    (full_desktop=False), re-observes in window scope BEFORE calling fallback, completes cleanly!
    now = [100.0]
    c = _build_routed_cmd(now)
    c.codex_binary = "codex.exe"
    c._codex_signed_in = True
    c.planner = "agy.exe"
    c.agent_keys = {}
    monkeypatch.setattr(voice.credential_store, "has_agent_api_key", lambda rid: False)

    observed_scopes = []

    def fake_observe(seq, target, goal, share_image, valid, *, ocr=False, full_desktop=False, zoom_box=None, **kw):
        observed_scopes.append((seq, full_desktop))
        if full_desktop:
            return _desktop_view(seq, color="white", label="Visible result")
        return screen(seq, "Visible result")

    monkeypatch.setattr(desk, "observe", fake_observe)

    called_routes = []

    def fake_next_turn_for_route(commands, route_id, model, goal, history, view, valid, *, notes=()):
        called_routes.append((route_id, view.scope))
        if route_id == "openai_sub":
            raise route_health.ProviderError("openai_sub", "rate_limited", "Busy", retry_after_s=45.0)
        return answer('reply "Verified from Antigravity fallback"'), {"input_tokens": 0, "output_tokens": 0}

    monkeypatch.setattr(task_model, "next_turn_for_route", fake_next_turn_for_route)
    assert c.run_text("Explain what is on screen")
    c.worker.join(10)
    assert called_routes == [("openai_sub", "desktop"), ("antigravity_sub", "window")]
    assert observed_scopes == [(1, True), (2, False)]  # Re-observed in window scope for antigravity_sub!
    assert "Verified from Antigravity fallback" in c.task_detail
    assert "Codex" in c.fallback_notice and "Antigravity" in c.fallback_notice
    # openai_sub is in temporary cooldown, NOT credit_exhausted!
    st_codex = c.route_health.effective_status("openai_sub", c.agent_routing["routes"]["openai_sub"])
    assert st_codex["status"] == "cooldown" and st_codex["cooldownRemainingS"] == 45
    trace_data = json.loads(c.task_report())
    assert trace_data["engine"] == "antigravity_sub"
    assert trace_data["failovers"] == 1 and trace_data["fallbackReason"] == "rate_limited"

    # 2. Paid fallback lock: when allow_paid_fallback=False, failover MUST STOP instead of billing openai_paid;
    #    when allow_paid_fallback=True, failover reaches openai_paid and meters tokens in SpendLedger!
    now2 = [200.0]
    c2 = _build_routed_cmd(now2)
    c2.codex_binary = "codex.exe"
    c2._codex_signed_in = True
    c2.agent_keys = {"openai_paid": "sk-agent-paid"}
    cfg2 = agent_routing.default_agent_routing()
    cfg2["routes"]["openai_paid"]["paid_opt_in"] = True
    cfg2["routes"]["openai_paid"]["enabled"] = True
    cfg2["routes"]["openai_paid"]["allow_paid_fallback"] = False
    c2.set_agent_routing(cfg2)

    paid_calls = []

    def fail_codex_then_paid(commands, route_id, model, goal, history, view, valid, *, notes=()):
        paid_calls.append(route_id)
        if route_id == "openai_sub":
            raise route_health.ProviderError("openai_sub", "quota_exhausted", "Codex quota reached")
        return answer('reply "Handled by OpenAI Paid"'), {"input_tokens": 200_000, "output_tokens": 10_000}

    monkeypatch.setattr(task_model, "next_turn_for_route", fail_codex_then_paid)
    assert c2.run_text("Explain this screen")
    c2.worker.join(10)
    assert paid_calls == ["openai_sub"]  # Blocked! Did NOT spill into openai_paid!
    assert "quota" in c2.message.casefold()

    # Now opt into allow_paid_fallback=True and reset codex quota so failover runs cleanly
    c2.route_health.reset_cooldown("openai_sub")
    cfg2["routes"]["openai_paid"]["allow_paid_fallback"] = True
    c2.set_agent_routing(cfg2)
    paid_calls.clear()
    assert c2.run_text("Explain this screen")
    c2.worker.join(10)
    assert paid_calls == ["openai_sub", "openai_paid"]
    assert "Handled by OpenAI Paid" in c2.task_detail
    spend = c2.route_health.ledger.snapshot("openai_paid", c2.agent_routing["routes"]["openai_paid"])
    assert spend["calls"] == 1 and spend["inputTokens"] == 200_000 and spend["outputTokens"] == 10_000
    assert spend["billedSpendUsd"] > 0.0

    # 3. STRICT ZERO-DUPLICATE-ACTION GUARD: once act() dispatches input, failure NEVER triggers failover!
    now3 = [300.0]
    c3 = _build_routed_cmd(now3)
    c3.codex_binary = "codex.exe"
    c3._codex_signed_in = True
    monkeypatch.setattr(voice.credential_store, "gemini_free_confirmed", lambda key: key == "AIza-free")
    c3.agent_keys = {"gemini_free": "AIza-free"}
    monkeypatch.setattr(voice.credential_store, "has_agent_api_key", lambda rid: rid == "gemini_free")
    dispatched_clicks = []
    plan_routes = []
    v_click = _desktop_view(1, color="white", label="Submit")
    monkeypatch.setattr(v_click, "check_pixels", lambda *a, **kw: None)
    monkeypatch.setattr(desk, "observe", lambda seq, *a, **kw: v_click)
    monkeypatch.setattr(win, "point_on_monitor", lambda x, y: True)
    monkeypatch.setattr(win, "window_at", lambda pt: (TARGET.hwnd, TARGET.pid, TARGET.app, "Chrome"))
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))

    def click_then_crash(pt, valid, arrived, g):
        arrived(pt)
        dispatched_clicks.append(pt)
        raise Unavailable("Click delivery uncertain after press.")

    monkeypatch.setattr(win, "click_point", click_then_crash)

    def plan_click(commands, route_id, model, goal, history, view, valid, *, notes=()):
        plan_routes.append(route_id)
        return answer("click 200 200"), {"input_tokens": 0, "output_tokens": 0}

    monkeypatch.setattr(task_model, "next_turn_for_route", plan_click)
    assert c3.run_text("Click the target button")
    c3.worker.join(10)
    assert len(dispatched_clicks) == 1          # Strictly ONE click, NEVER duplicated!
    assert plan_routes == ["openai_sub"]        # Never failed over to gemini_free after dispatch!

    # 4. Ask-only and Guide-only stay strictly read-only across automatic failover!
    monkeypatch.setattr(desk, "observe", fake_observe)
    now4 = [400.0]
    c4 = _build_routed_cmd(now4)
    c4.codex_binary = "codex.exe"
    c4._codex_signed_in = True
    c4.agent_keys = {"gemini_free": "AIza-free"}
    ask_routes = []

    def ask_failover(commands, route_id, model, goal, history, view, valid, *, notes=()):
        ask_routes.append(route_id)
        if route_id == "openai_sub":
            raise route_health.ProviderError("openai_sub", "rate_limited", "Busy", retry_after_s=30.0)
        assert view.scope == "window" and task_model._gemini_frame(commands, view) is None
        return answer('reply "Read-only explanation from Gemini Free"'), {"input_tokens": 0, "output_tokens": 0}

    monkeypatch.setattr(task_model, "next_turn_for_route", ask_failover)
    assert c4.set_ask_only(True) is True
    assert c4.run_text("What is on my screen?")
    c4.worker.join(10)
    assert ask_routes == ["openai_sub", "gemini_free"]
    assert "Read-only explanation from Gemini Free" in c4.task_detail
    assert c4.ask_only is True

    # Guide-only failover updates guide.provider cleanly and emits zero clicks
    c4.set_ask_only(False)
    c4.route_health.reset_cooldown("openai_sub")
    guide_routes = []

    def guide_failover(commands, route_id, model, goal, history, view, valid, *, notes=()):
        guide_routes.append(route_id)
        if route_id == "openai_sub":
            raise route_health.ProviderError("openai_sub", "rate_limited", "Busy", retry_after_s=30.0)
        assert view.scope == "window" and task_model._gemini_frame(commands, view) is None
        return answer('reply "Click the File menu first."'), {"input_tokens": 0, "output_tokens": 0}

    monkeypatch.setattr(task_model, "next_turn_for_route", guide_failover)
    assert c4.run_text("Guide me through saving this file")
    c4.worker.join(10)
    assert guide_routes == ["openai_sub", "gemini_free"]
    assert c4.guide is not None and c4.guide.provider == "gemini"
    assert "File menu" in c4.guide.text


def test_v0161_openai_pace_effort_fallback_test_connection_and_pinned_marks_across_tasks(monkeypatch, tmp_path):
    from utils import task_openai

    monkeypatch.setattr(task_openai, "_UNSUPPORTED_OPTIONS", {})

    # 1. Pace-aware reasoning.effort + minimal -> low cached fallback
    seen_efforts = []

    def fake_poster(key, body):
        payload = json.loads(body.decode("utf-8"))
        eff = (payload.get("reasoning") or {}).get("effort")
        seen_efforts.append(eff)
        if eff == "minimal" and payload["model"] == "gpt-6.2-sol":
            raise task_openai._RejectedOptionError(400, "Unsupported value: 'minimal' for reasoning.effort")
        return {
            "status": "completed",
            "output_text": json.dumps({
                "action": 'reply "ok"', "steps": [], "expect": "ok", "review": False, "annotations": []
            }),
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }

    frame = Image.new("RGB", (300, 180), "white")
    task_openai.next_action_with_usage("sk-test", "gpt-6.1-terra", "{}", frame, lambda: True, pace="quick", poster=fake_poster)
    task_openai.next_action_with_usage("sk-test", "gpt-6.1-terra", "{}", frame, lambda: True, pace="balanced", poster=fake_poster)
    task_openai.next_action_with_usage("sk-test", "gpt-6.1-terra", "{}", frame, lambda: True, pace="precise", poster=fake_poster)
    assert seen_efforts == ["minimal", "low", "medium"]

    seen_efforts.clear()
    task_openai.next_action_with_usage("sk-test", "gpt-6.2-sol", "{}", None, lambda: True, pace="quick", poster=fake_poster)
    task_openai.next_action_with_usage("sk-test", "gpt-6.2-sol", "{}", None, lambda: True, pace="quick", poster=fake_poster)
    assert seen_efforts == ["minimal", "low", "low"]

    # 2. Zero-token OpenAI test_connection calls GET /v1/models/<model>
    ok, label, ms = task_openai.test_connection(
        "sk-test", "gpt-6.1-terra",
        getter=lambda key, path, timeout=10.0: (200, b'{"id":"gpt-6.1-terra"}', {}) if path == "/v1/models/gpt-6.1-terra" else (404, b"{}", {}),
    )
    assert ok is True and label.startswith("Verified · ") and ms >= 1

    # 3. Runner.run() preserves pinned annotations across a new task while clearing unpinned marks
    v1 = _desktop_view(1, color="white", label="Play")
    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1],
        replies=[answer('reply "Still watching"')],
    )
    c = live.cmd
    c.set_annotations([
        {"id": "p1", "kind": "circle", "screen": 1, "rect": [100, 100, 80, 28], "pin": True, "spotlight": True},
        {"id": "u1", "kind": "box", "screen": 1, "rect": [200, 100, 80, 28], "pin": False},
    ])
    live.run("Check status")
    assert [m["id"] for m in c.annotations] == ["p1"]


def test_v0162_dropdown_navigation_menu_open_target_and_scroll_boundary_feedback(monkeypatch, tmp_path):
    # 1. Target.menu_open preserves equality with plain Target(...)
    t_plain = desktop.Target(123, 45, 67, "Chrome")
    t_menu = desktop.Target(123, 45, 67, "Chrome", menu_open=True)
    assert t_plain == t_menu and t_menu.menu_open is True and t_plain.menu_open is False

    # 2. HTML <select> combobox -> popup listitem focus allows press down + press enter without crashing!
    v1 = _desktop_view(1, color="white", label="Country")
    combo_hit = Hit(v1.target, "combobox", "Country", (100, 100, 180, 30), "combo-1")
    v1.hits[1] = combo_hit
    sent_keys = []
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_keys.append(keys))
    monkeypatch.setattr(desk, "focused", lambda target: ("popup-item-2", "listitem"))

    live = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v1, _desktop_view(2, color="gray", label="Country popup"), _desktop_view(3, color="black", label="Canada")],
        replies=[
            answer("press down"),
            answer("press enter"),
            answer('done "Canada"'),
        ],
    )
    # Seed runner with active combobox last_field as if Turn 1 clicked the <select>
    orig_init = tasks.Runner.__init__

    def seeded_init(self, commands, job, goal):
        orig_init(self, commands, job, goal)
        self.last_field = desk.InputField.selected(combo_hit)

    monkeypatch.setattr(tasks.Runner, "__init__", seeded_init)
    live.run("Choose Canada from the dropdown")
    assert len(sent_keys) == 2  # Both down and enter delivered cleanly without "input field changed"!
    assert "reports completion" in live.cmd.message

    # 3. Scroll on desktop wallpaper returns explicit window-miss + ctrl+f guidance
    monkeypatch.setattr(tasks.Runner, "__init__", orig_init)
    v_same = _desktop_view(1, color="white", label="Tall Page")
    live2 = _openai_rig(
        monkeypatch, tmp_path,
        screens=[v_same, v_same, v_same],
        replies=[
            answer("scroll 300 300 0 -12"),
            answer('reply "Stopped after boundary hint"'),
        ],
    )
    monkeypatch.setattr(win, "window_at", lambda pt: (555, 12, "explorer", "Program Manager"))
    live2.run("Scroll down the page")
    assert len(live2.contexts) >= 2
    prev_obs = live2.contexts[-1]["previous_steps"][0]["observed"]
    assert "page did not move" in prev_obs.casefold() and "ctrl+f" in prev_obs.casefold()


def test_v0162_antigravity_steps_batching_spatial_ocr_and_stage_b_vision_promotion(monkeypatch, tmp_path):
    from utils import agent_routing, config_paths, route_health, screen_vision, task_batch, voice_commands as voice

    # 1. Antigravity non-image batching: open "Calculator" + steps: ['type "142.5*3.2-18.4"', "press enter"]
    no_img_view = screen(1, "Start")
    cmds = task_batch.validate_batch(
        ['open "Calculator"', 'type "142.5*3.2-18.4"', "press enter"],
        no_img_view,
        "Calculate 142.5*3.2-18.4 in Calculator",
        tasks.parse_action,
        tasks.review_needed,
        autonomous=False,
        key_resolver=desk.resolve_keys,
        valid_text_fn=desk._valid_type_text,
    )
    assert [c.verb for c in cmds] == ["open", "type", "press"]

    # 2. Spatial ocr_elements populated cleanly in desk.observe(full_desktop=False) deduplicating UIA controls
    fake_img = Image.new("RGB", (1000, 500), "white")
    fake_row = SimpleNamespace(
        target=TARGET, title="Canvas Demo - Chrome", display=SimpleNamespace(number=1), minimized=False
    )
    monkeypatch.setattr(win, "_default_input_desktop", lambda: True)
    monkeypatch.setattr(win, "bounds", lambda t: (0, 0, 1000, 500))
    monkeypatch.setattr(win, "elements", lambda t: [Hit(TARGET, "button", "Export", (10, 10, 80, 30), "b1")])
    monkeypatch.setattr(win, "visible", lambda t, p: True)
    monkeypatch.setattr(win, "display_rects", lambda: [{"number": 1, "primary": True, "rect": [0, 0, 2560, 1440]}])
    monkeypatch.setattr(desk, "_inventory_for_observe", lambda t: ([fake_row], [], []))
    monkeypatch.setattr(desktop, "foreground", lambda: TARGET)
    monkeypatch.setattr(screen_vision, "capture_masked", lambda box, rows: fake_img)
    monkeypatch.setattr(
        screen_vision,
        "read_text",
        lambda img: [
            [{"text": "Export", "rect": [10, 10, 80, 30]}],  # Duplicate of UIA -> deduplicated!
            [{"text": "Canvas", "rect": [200, 200, 70, 24]}, {"text": "Mute", "rect": [275, 200, 50, 24]}],
        ],
    )
    obs = desk.observe(1, TARGET, "Click Canvas Mute", False, lambda: True, full_desktop=False)
    assert obs.prompt["open_windows"][0]["title"] == "Canvas Demo - Chrome"
    assert obs.prompt["active_window_state"] in ("normal", "maximized", "fullscreen")
    assert obs.prompt["monitors"] == [{"number": 1, "primary": True}]
    assert len(obs.prompt["ocr_elements"]) == 1
    assert obs.prompt["ocr_elements"][0]["text"] == "Canvas Mute"
    assert obs.prompt["ocr_elements"][0]["center_percent"] == [26, 42]

    # 3. Stage-B UIA-sparse promotion promotes antigravity_sub -> gemini_free (and respects Paid Opt-In!)
    host = SimpleNamespace(
        settings=dict(config_paths.DEFAULT_SETTINGS),
        client_enabled=True,
        _transcription_state_lock=threading.RLock(),
        is_transcription_busy=lambda: False,
    )
    c = voice.Commands(host, SimpleNamespace(foreground=lambda: TARGET))
    c.route_health = route_health.RouteHealthTracker(ledger=route_health.SpendLedger(tmp_path / "stageb.sqlite3"))
    c.configure(True, True, True, "f8")
    c.assistant.enabled = c.assistant.tasks = True
    c.planner = "agy.exe"
    c.agent_keys = {"gemini_free": "AIza-free-vision"}
    monkeypatch.setattr(voice.credential_store, "gemini_free_confirmed",
                        lambda key: key in ("AIza-free-vision", "AIza-legacy-d2-test-key"))
    cfg = agent_routing.default_agent_routing()
    cfg["route_order"] = ["antigravity_sub", "gemini_free", "openai_sub", "gemini_paid", "openai_paid"]
    c.set_agent_routing(cfg)
    monkeypatch.setattr(voice.credential_store, "has_agent_api_key", lambda rid: rid == "gemini_free")

    # A Gemini key alone never promotes the active-window view to a desktop capture.
    assert not c._route_uses_full_desktop("gemini_free")
    assert c.effective_agent_route_for_goal("What's on my screen?")[0] == "antigravity_sub"
    assert c.set_gemini_scope("desktop")
    # Stage-B triggers because Chrome has <= 4 controls and desktop sharing is allowed.
    scopes = []
    def fake_obs(seq, target, goal, share_image, valid, *, full_desktop=False, **kw):
        scopes.append(full_desktop)
        return _desktop_view(seq, color="white", label="Canvas") if full_desktop else screen(seq, "One")

    monkeypatch.setattr(desk, "observe", fake_obs)
    called_routes = []
    def fake_route(commands, route_id, model, goal, history, view, valid, *, notes=(), pace="balanced"):
        called_routes.append(route_id)
        return answer('reply "Promoted to vision cleanly"'), {"input_tokens": 0, "output_tokens": 0}

    monkeypatch.setattr(task_model, "next_turn_for_route", fake_route)
    assert c.run_text("Task: toggle mute on this page")
    c.worker.join(8)
    assert scopes == [False, True]
    assert called_routes == ["gemini_free"]
    assert c.snapshot()["visionNotice"] == ""
    assert c.snapshot()["recentRuns"][0]["visionPreferred"] is True

    # 4. A legacy Decision 2 session key must respect exactly the same image grant.
    c2 = voice.Commands(host, SimpleNamespace(foreground=lambda: TARGET))
    c2.configure(True, True, True, "f8")
    c2.assistant.enabled = c2.assistant.tasks = True
    c2.set_decision("AIza-legacy-d2-test-key", 5, False)
    c2.set_task_provider("gemini")
    monkeypatch.setattr(voice.credential_store, "has_agent_api_key", lambda rid: False)
    job2 = voice.Request(1, 0.0, TARGET)
    runner2 = tasks.Runner(c2, job2, "Check the dashboard")
    assert runner2.route_id == "gemini_free" and not runner2.full_desktop and not runner2.share_image
    assert c2.set_gemini_scope("window")
    runner2 = tasks.Runner(c2, job2, "Check the dashboard")
    assert runner2.share_image and not runner2.full_desktop
    assert c2.set_gemini_scope("desktop")
    runner2 = tasks.Runner(c2, job2, "Check the dashboard")
    assert runner2.full_desktop and runner2.autonomous


def test_v0162_try_sendinput_paste_preserves_concurrent_clipboard_change(monkeypatch):
    from utils import windows_input as wi

    if not wi.sys.platform.startswith("win"):
        pytest.skip("Win32 paste helper")
    restored = []
    seqs = iter([100, 101])  # Sequence changed during paste (user/app copied something else!)
    monkeypatch.setattr(wi, "get_focused_control", lambda: 1234)
    monkeypatch.setattr(wi, "_check_insertion_target", lambda hwnd: None)
    monkeypatch.setattr(wi, "clipboard_contains_non_text_data", lambda: False)
    monkeypatch.setattr(wi, "get_clipboard_text", lambda: "old-clip")
    monkeypatch.setattr(wi, "set_clipboard_text", lambda text: True)
    monkeypatch.setattr(wi, "get_clipboard_sequence_number", lambda: next(seqs))
    monkeypatch.setattr(wi, "_send_input", lambda n, p, s: 4)
    monkeypatch.setattr(wi.time, "sleep", lambda s: None)
    monkeypatch.setattr(wi, "restore_clipboard_text", lambda prev: restored.append(prev))

    assert wi.try_sendinput_paste("pasted payload", target_hwnd=1234) is True
    assert restored == []  # Did NOT clobber concurrent clipboard copy!

    # When sequence is unchanged, previous clipboard IS restored
    seqs2 = iter([200, 200])
    monkeypatch.setattr(wi, "get_clipboard_sequence_number", lambda: next(seqs2))
    assert wi.try_sendinput_paste("pasted payload", target_hwnd=1234) is True
    assert restored == ["old-clip"]


def test_v0162_live_bench_fixes_non_vision_type_batch_scroll_36_and_steps_truncation(monkeypatch):
    import sys
    from utils import task_batch

    # 1. Non-vision antigravity_sub accepts type "142.5*3.2-18.4" + steps=["press enter"] without an image
    no_img_view = screen(1, "Start")
    parsed_type = tasks.parse_action(answer('type "142.5*3.2-18.4"'), no_img_view)
    assert parsed_type.verb == "type" and parsed_type.args["text"] == "142.5*3.2-18.4"
    cmds = task_batch.validate_batch(
        ['type "142.5*3.2-18.4"', "press enter"],
        no_img_view,
        "Calculate 142.5*3.2-18.4 in Calculator",
        tasks.parse_action,
        tasks.review_needed,
        autonomous=False,
        key_resolver=desk.resolve_keys,
        valid_text_fn=desk._valid_type_text,
    )
    assert [c.verb for c in cmds] == ["type", "press"]

    # 2. screen_windows.scroll() accepts ticks up to 36 (matching desktop_tasks.py) and rejects 0 / 37
    monkeypatch.setattr(win, "bounds", lambda w: (0, 0, 1000, 800))
    monkeypatch.setattr(win, "visible", lambda w, pt: True)
    monkeypatch.setattr(win, "glide", lambda dest, valid: None)
    monkeypatch.setattr(win, "protect", lambda w: None)
    monkeypatch.setattr(win, "_wait_free", lambda valid: True)
    monkeypatch.setattr(win, "_near", lambda a, b, tol=2: True)
    monkeypatch.setattr(win, "cursor", lambda: (500, 400))
    monkeypatch.setattr(win.time, "sleep", lambda s: None)
    if sys.platform == "win32":
        sent_wheels = []
        from utils import windows_input as wi
        monkeypatch.setattr(wi, "_send_input", lambda n, p, s: sent_wheels.append(n) or n)
        res_36 = win.scroll(TARGET, "scroll down", lambda: True, lambda pt: None, point=(500, 400), ticks=36, verify=False)
        assert "Scroll" in res_36 and len(sent_wheels) >= 1
        with pytest.raises(Unavailable):
            win.scroll(TARGET, "scroll down", lambda: True, lambda pt: None, point=(500, 400), ticks=37, verify=False)

    # 3. task_model._validate_answer() safely truncates 6-12 valid printable steps to [:5] instead of crashing
    long_ans = {
        "action": "click #1",
        "steps": [f'type #{i} "val"' for i in range(2, 9)],  # 7 valid steps
        "expect": "Fill fields",
        "review": False,
    }
    validated = task_model._validate_answer(long_ans)
    assert len(validated["steps"]) == 5
    assert validated["steps"] == long_ans["steps"][:5]

    # Still rejects invalid types, non-printable chars, or >12 spam steps
    with pytest.raises(Unavailable):
        task_model._validate_answer({**long_ans, "steps": ["wait 100"] * 13})
    with pytest.raises(Unavailable):
        task_model._validate_answer({**long_ans, "steps": ["bad\x00step"]})

    # 4. press enter after type when was_focused != focus (e.g. Chrome ctrl+f Find bar) never raises TypeError!
    v_find = _desktop_view(1, color="white", label="Find")
    v_find.hits[1] = Hit(v_find.target, "document", "Page", (0, 0, 800, 600), "doc-1", focused=True)
    sent_enter = []
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_enter.append(keys))
    monkeypatch.setattr(desktop, "foreground", lambda: v_find.target)
    monkeypatch.setattr(desk, "focused", lambda target: ("find-edit-2", "edit"))
    monkeypatch.setattr(win, "protect", lambda target: None)
    runner = object.__new__(tasks.Runner)
    runner.c = SimpleNamespace(
        desktop=SimpleNamespace(foreground=lambda: v_find.target),
        annotations=[],
        lock=threading.RLock(),
        phase="checking",
        title="",
        message="",
        rect=None,
    )
    runner.job = SimpleNamespace(changing_window=False, delivered=None)
    runner.valid = lambda: True
    runner.stage = lambda *a, **kw: None
    runner.begin = lambda: True
    runner.autonomous = True
    runner.goal = "Find Target Reference Block"
    runner.last_field = desk.InputField(v_find.target, ("find-edit-2", "edit"))
    runner.glide_seconds = 0.0
    runner._contact = None
    assert runner.act(v_find, tasks.Command("press", {"keys": ["return"]}, "press enter"), answer("press enter")) == "Sent keyboard shortcut"
    assert sent_enter == [(13,)]


def test_v0162_non_autonomous_rejected_steps_batch_recovers_cleanly_without_sending_input(rig, monkeypatch):
    # On non-autonomous antigravity_sub, a rejected multi-step batch (e.g. typing during a "Submit/Save" goal)
    # must recover cleanly with zero input sent so the planner returns one single-line action instead of crashing!
    rig.cmd.planner = "agy"
    rig.screens = [screen(1, "Name", "Submit")]
    seen_contexts = []
    replies = [
        {"action": 'type #1 "Ada"', "steps": ['click #2'], "expect": "Fill and submit", "review": False},
        answer('reply "Recovered to single action cleanly"'),
    ]

    def cli_turn(binary, context, valid):
        seen_contexts.append(json.loads(context))
        return replies.pop(0)

    monkeypatch.setattr(task_model, "_subscription", cli_turn)
    rig.run("Fill Name with Ada and submit the form")
    assert rig.actions == []  # Zero unreviewed input sent!
    assert len(seen_contexts) == 2
    assert "Invalid batch (no input sent)" in seen_contexts[1]["previous_steps"][0]["observed"]
    assert "steps=[]" in seen_contexts[1]["previous_steps"][0]["observed"]
    assert "Recovered to single action cleanly" in rig.cmd.task_detail


def test_v0163_rightclick_element_id_parsing_dispatch_and_settle(rig, monkeypatch):
    from utils import task_openai

    # Prompt instructions document rightclick #N, single-turn click batching, and hidden-extension F2 hint
    assert "rightclick #N" in task_openai.OPENAI_INSTRUCTIONS
    assert "double extension" in task_openai.OPENAI_INSTRUCTIONS
    assert "Never put two `click` or `type #N`" in task_openai.OPENAI_INSTRUCTIONS
    assert "rightclick #N" in task_model.INSTRUCTIONS
    assert "double extension" in task_model.INSTRUCTIONS
    assert "Never put two click or type #N" in task_model.INSTRUCTIONS

    v1 = screen(1, "draft.txt")
    v2 = screen(2, "draft.txt", "Rename")
    cmd_rc = tasks.parse_action(answer("rightclick #1"), v1)
    assert cmd_rc.verb == "el_press" and cmd_rc.args["el"] == 1 and cmd_rc.args["button"] == "right"
    assert cmd_rc.as_written == "rightclick #1"

    cmd_rc_alias = tasks.parse_action(answer("right_click #1"), v1)
    assert cmd_rc_alias.verb == "el_press" and cmd_rc_alias.args["button"] == "right"

    with pytest.raises(Unavailable):
        tasks.parse_action(answer("rightclick #1 extra"), v1)

    # Clicking #1 then right-clicking #1 must NOT collide as repeated steps, and dispatch gets "right click"
    gestures = []

    def fake_dispatch(hit, valid, arrived, gesture="click"):
        gestures.append((hit.name, gesture))
        arrived(hit.center)
        return "Right click sent" if gesture == "right click" else "Click sent"

    monkeypatch.setattr(win, "dispatch", fake_dispatch)
    rig.screens = [v1, screen(2, "draft.txt", "Selected"), v2]
    rig.replies = ["click #1", "rightclick #1", 'done "Rename"']
    rig.run("Open the context menu for draft.txt")
    assert gestures == [("draft.txt", "click"), ("draft.txt", "right click")]
    assert "reports completion" in rig.cmd.message


def test_v0163_done_corroboration_survives_redundant_penultimate_click(rig, monkeypatch):
    # Turn 1 changes screen ("renamed_report"); Turn 2 does a redundant click on the same screen
    # (so last_changed=False, any_changed=True); Turn 3 calls done with visible corroborated evidence -> PASS!
    monkeypatch.setattr(win, "dispatch", lambda hit, valid, arrived, gesture="click": "Click sent")
    v1 = screen(1, "draft_old")
    v2 = screen(2, "renamed_report")
    v3 = screen(3, "renamed_report")
    rig.screens = [v1, v2, v3]
    rig.replies = ["click #1", "click #1", 'done "renamed_report"']
    rig.run("Rename file to renamed_report")
    assert "reports completion" in rig.cmd.message
    assert rig.cmd.task_detail == "renamed_report"

    # Zero-change run (any_changed=False, last_changed=False) STILL fails verification!
    rig.observations.clear()
    same_a = screen(1, "draft_old")
    same_b = screen(2, "draft_old")
    rig.screens = [same_a, same_b]
    rig.replies = ["click #1", 'done "draft_old"']
    rig.run("Task: change draft_old")
    assert "Could not verify" in rig.cmd.message


def test_v0163_progressing_el_press_find_next_allows_up_to_8_while_stuck_stops_fast(rig, monkeypatch):
    # 1. Progressing "Find Next" clicks (screen changes each click) succeed across 6 clicks!
    clicks = []

    def fake_dispatch(hit, valid, arrived, gesture="click"):
        clicks.append(hit.name)
        return "Click sent"

    monkeypatch.setattr(win, "dispatch", fake_dispatch)
    rig.screens = [screen(i, "Find Next", f"Match {i}") for i in range(1, 8)]
    rig.replies = ["click #1"] * 6 + ['done "Match 7"']
    rig.run("Task: click Find Next until Match 7")
    assert len(clicks) == 6
    assert "reports completion" in rig.cmd.message

    # 2. Stuck identical clicks (no screen change) STILL stop immediately on repeat #2!
    clicks.clear()
    rig.observations.clear()
    stuck = screen(1, "Find Next", "Match 1")
    rig.screens = [stuck, stuck, stuck, stuck]
    rig.replies = ["click #1", "click #1", "click #1"]
    rig.run("Task: click Find Next repeatedly")
    assert len(clicks) == 1
    assert "Repeated step" in rig.cmd.message


def test_v0163_file_explorer_press_f2_allowed_and_delete_still_reviewed(monkeypatch):
    explorer_target = desktop.Target(501, 601, 701, "File Explorer")
    v_exp = _desktop_view(1, color="white", label="draft.txt")
    v_exp.target = explorer_target
    v_exp.hits[1] = Hit(explorer_target, "listitem", "draft.txt", (20, 40, 120, 24), "item-1", focused=True)

    sent_keys = []
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent_keys.append(keys))
    monkeypatch.setattr(desktop, "foreground", lambda: explorer_target)
    monkeypatch.setattr(desk, "focused", lambda target: ("item-1", "listitem"))
    monkeypatch.setattr(win, "protect", lambda target: None)

    runner = object.__new__(tasks.Runner)
    runner.c = SimpleNamespace(
        desktop=SimpleNamespace(foreground=lambda: explorer_target),
        annotations=[],
        lock=threading.RLock(),
        phase="checking",
        title="",
        message="",
        rect=None,
    )
    runner.job = SimpleNamespace(changing_window=False, delivered=None)
    runner.valid = lambda: True
    runner.stage = lambda *a, **kw: None
    runner.begin = lambda: True
    runner.autonomous = True
    runner.goal = "Rename draft.txt to final.txt"
    # Simulate prior field being a different control (e.g. search box or previous item)
    runner.last_field = desk.InputField(explorer_target, ("other-edit", "edit"))
    runner.glide_seconds = 0.0
    runner._contact = None

    # press f2 on File Explorer listitem must succeed cleanly (no "The input field changed")!
    res = runner.act(v_exp, tasks.Command("press", {"keys": ["f2"]}, "press f2"), answer("press f2"))
    assert res == "Sent keyboard shortcut"
    assert len(sent_keys) == 1

    # press del on a deletion goal MUST STILL require review!
    del_cmd = tasks.parse_action(answer("press del"), v_exp)
    assert tasks.review_needed(del_cmd, "Delete draft.txt in File Explorer", None, None, autonomous=True)


def test_v0163_adaptive_wide_overview_edge_parallel_prefetch_uia_and_latency_telemetry(monkeypatch, tmp_path):
    # 1. Adaptive wide dual-monitor overview edge: 2048 -> 2400 only when aspect >= 2.6
    wide_raw = Image.new("RGB", (4480, 1440), "white")
    std_raw = Image.new("RGB", (2560, 1440), "white")
    assert desk._overview(wide_raw, 2048).width == 2400
    assert desk._overview(std_raw, 2048).width == 2048
    assert desk._overview(wide_raw, 1600).width == 1600
    assert desk._overview(wide_raw, 2560).width == 2560

    # 2. screen_windows.warm_reader() never raises on any platform
    assert isinstance(win.warm_reader(), bool)

    # 3. Parallel speculative UIA in prefetch_desktop() reuses cached UIA rows in observe(use_prefetch=True),
    #    invalidates when window bounds change, and NEVER bypasses win.ProtectedField!
    fg = desktop.Target(910, 920, 930, "Notepad")
    hit = Hit(fg, "edit", "Editor", (10, 10, 400, 300), "edit-1", raw_name="Editor")
    frame = Image.new("RGB", (800, 400), "white")
    win_row = SimpleNamespace(
        target=fg,
        title="Notes",
        minimized=False,
        display=SimpleNamespace(number=1, rect=(0, 0, 800, 400)),
        rect=(0, 0, 600, 360),
    )
    uia_calls = []
    bounds_state = {"box": (0, 0, 600, 360)}

    monkeypatch.setattr(win, "_default_input_desktop", lambda: True)
    monkeypatch.setattr(win, "warm_reader", lambda: True)
    monkeypatch.setattr(win, "bounds", lambda t: bounds_state["box"])
    monkeypatch.setattr(win, "visible", lambda t, pt: True)
    monkeypatch.setattr(desk, "_inventory_for_observe", lambda t: ([win_row], [], None))
    monkeypatch.setattr(desk, "_display_key", lambda: ((1, (0, 0, 800, 400), True),))
    monkeypatch.setattr(desk.screen_vision, "capture_desktop", lambda rows: (frame, (0, 0, 800, 400)))
    monkeypatch.setattr(win, "elements", lambda t: uia_calls.append(1) or [hit])

    desk._clear_prefetched()
    assert desk.prefetch_desktop(fg, sync=True) is True
    assert len(uia_calls) == 1  # Prefetch scanned UIA once in parallel

    view_hit = desk.observe(1, fg, "Type hello", True, lambda: True, full_desktop=True, use_prefetch=True)
    assert len(uia_calls) == 1  # Reused cached UIA rows (ZERO duplicate scan!)
    assert len(view_hit.hits) == 1

    # Moving/resizing window invalidates cached UIA and triggers a fresh scan
    desk._clear_prefetched()
    assert desk.prefetch_desktop(fg, sync=True) is True
    bounds_state["box"] = (20, 20, 620, 380)
    desk.observe(2, fg, "Type hello", True, lambda: True, full_desktop=True, use_prefetch=True)
    assert len(uia_calls) == 3  # Prefetch + fresh scan on bounds mismatch!

    # ProtectedField during prefetch MUST still raise ProtectedField in observe() (never bypassed!)
    desk._clear_prefetched()
    bounds_state["box"] = (0, 0, 600, 360)
    monkeypatch.setattr(win, "elements", lambda t: (_ for _ in ()).throw(win.ProtectedField("Password box")))
    assert desk.prefetch_desktop(fg, sync=True) is True
    with pytest.raises(win.ProtectedField):
        desk.observe(3, fg, "Type hello", True, lambda: True, full_desktop=True, use_prefetch=True)
    desk._clear_prefetched()

    # 4. _plan_with_failover() records live latency telemetry into RouteHealthTracker
    v1 = _desktop_view(1, color="white", label="Ready")
    live = _openai_rig(monkeypatch, tmp_path, screens=[v1], replies=[answer('reply "Done"')])
    live.run("What is on screen?")
    route_st = live.cmd.route_health.effective_status("openai_paid", {"paid_opt_in": True})
    assert route_st["recentSuccesses"] >= 1
    assert route_st["lastLatencyMs"] >= 1
    assert route_st["avgLatencyMs"] >= 1
    assert route_st["successRatePct"] == 100


def test_v0164_malformed_steps_sanitization_and_runner_recovery(monkeypatch, tmp_path):
    # 1. _validate_answer strips whitespace and drops empty/whitespace-only steps cleanly
    clean = task_model._validate_answer({
        "action": "press ctrl+f",
        "steps": ["  ", 'type "alpha"', "", "  press enter  "],
        "expect": "Search",
        "review": False,
    })
    assert clean["steps"] == ['type "alpha"', "press enter"]

    # 2. Non-list, non-string, >12 items, or non-printable chars raise BadStepsFormat (subclass of Unavailable)
    for bad in ("not-a-list", [123], ["wait 100"] * 13, ["bad\x00step"]):
        with pytest.raises(task_model.BadStepsFormat):
            task_model._validate_answer({"action": "wait 100", "steps": bad, "expect": "x", "review": False})

    # 3. Runner recovers cleanly from BadStepsFormat mid-task (ZERO input sent!) instead of aborting
    v1 = _desktop_view(1, color="white", label="Ready")
    live = _openai_rig(monkeypatch, tmp_path, screens=[v1], replies=[
        {"action": "wait 100", "steps": [None, 42], "expect": "Bad steps", "review": False, "annotations": []},
        answer('reply "Recovered after malformed steps"'),
    ])
    live.run("Find target text and report")
    assert len(live.contexts) == 2
    assert "Invalid batch steps (no input sent)" in live.contexts[1]["previous_steps"][0]["observed"]
    assert "Recovered after malformed steps" in live.cmd.task_detail

    # 4. Pre-execution batch rejections allow up to 5 zero-input recoveries with explicit click/#N guidance
    live2 = _openai_rig(monkeypatch, tmp_path, screens=[v1], replies=[
        {"action": "click 100 100", "steps": ["click 200 200"], "expect": "Two clicks", "review": False, "annotations": []},
        {"action": "click 100 100", "steps": ["click 200 200"], "expect": "Two clicks", "review": False, "annotations": []},
        {"action": "click 100 100", "steps": ["click 200 200"], "expect": "Two clicks", "review": False, "annotations": []},
        {"action": "click 100 100", "steps": ["click 200 200"], "expect": "Two clicks", "review": False, "annotations": []},
        answer('reply "Sent single action cleanly"'),
    ])
    live2.run("Fill form and check box")
    assert len(live2.contexts) == 5
    assert "Never put two click or type #N" in live2.contexts[-1]["previous_steps"][-1]["observed"]
    assert "Sent single action cleanly" in live2.cmd.task_detail


def test_v0164_paraphrased_multi_token_corroborates_and_explorer_hidden_ext_hint(monkeypatch):
    # 1. Paraphrased multi-token done evidence succeeds when all real identifiers match screen
    view = screen(1, "OPENED: Item 26 · Billing Alerts")
    assert view.corroborates("Clicked Item 26 · Billing Alerts in the right detail pane")
    assert view.corroborates("Item 26 Billing Alerts opened in main content panel")
    assert view.corroborates("Billing Alerts is now opened in the right detail pane")

    # Still strictly fail-closed on mismatched numbers, hallucinated nouns, pure framing words, or unverified status
    assert not view.corroborates("Clicked Item 27 · Billing Alerts in the right detail pane")
    assert not view.corroborates("Opened right detail pane")
    assert not screen(1, "Page 26").corroborates("Clicked Item 26 in Antarctica")
    assert not screen(1, "Unchanged").corroborates("Item archived")
    assert not screen(1, "Blank").corroborates("Already fullscreen")

    # 2. File Explorer observe() emits explorer_hint when HideFileExt=1, and omits it on ordinary apps
    exp_target = desktop.Target(710, 720, 730, "File Explorer")
    chrome_target = desktop.Target(711, 721, 731, "Chrome")
    hit = Hit(exp_target, "listitem", "report_draft", (20, 40, 140, 24), "item-1", raw_name="report_draft")
    frame = Image.new("RGB", (640, 360), "white")

    monkeypatch.setattr(win, "_default_input_desktop", lambda: True)
    monkeypatch.setattr(win, "bounds", lambda t: (0, 0, 640, 360))
    monkeypatch.setattr(win, "visible", lambda t, pt: True)
    monkeypatch.setattr(win, "elements", lambda t: [hit])
    monkeypatch.setattr(desk, "_explorer_hides_extensions", lambda: True)
    monkeypatch.setattr(desk, "_display_key", lambda: ((1, (0, 0, 640, 360)),))
    monkeypatch.setattr(desk.screen_vision, "capture_desktop", lambda rows: (frame, (0, 0, 640, 360)))
    monkeypatch.setattr(desk.screen_vision, "capture_masked", lambda box, rows: frame)
    monkeypatch.setattr(desk.screen_vision, "read_text", lambda img: [])

    exp_row = SimpleNamespace(target=exp_target, title="Scratch", minimized=False,
                              display=SimpleNamespace(number=1, rect=(0, 0, 640, 360)), rect=(0, 0, 640, 360))
    monkeypatch.setattr(desk, "_inventory_for_observe", lambda t: ([exp_row], [], None))
    monkeypatch.setattr(desktop, "foreground", lambda: exp_target)
    v_exp_fd = desk.observe(1, exp_target, "Rename report_draft to report_final.txt", True, lambda: True, full_desktop=True)
    assert "explorer_hint" in v_exp_fd.prompt and "WITHOUT the extension" in v_exp_fd.prompt["explorer_hint"]
    v_exp_win = desk.observe(2, exp_target, "Rename report_draft to report_final.txt", False, lambda: True, full_desktop=False)
    assert "explorer_hint" in v_exp_win.prompt

    # Non-Explorer window NEVER gets explorer_hint
    ch_row = SimpleNamespace(target=chrome_target, title="Form", minimized=False,
                             display=SimpleNamespace(number=1, rect=(0, 0, 640, 360)), rect=(0, 0, 640, 360))
    monkeypatch.setattr(desk, "_inventory_for_observe", lambda t: ([ch_row], [], None))
    monkeypatch.setattr(desktop, "foreground", lambda: chrome_target)
    v_ch = desk.observe(3, chrome_target, "Submit form", True, lambda: True, full_desktop=True)
    assert "explorer_hint" not in v_ch.prompt


@pytest.mark.parametrize("source", ["gemini_free", "gemini_paid", "decision"])
def test_gemini_scope_applies_to_real_payload_and_prefetch(source, monkeypatch, tmp_path):
    from utils import credential_store, task_gemini, voice_commands as voice
    host = SimpleNamespace(settings={}, client_enabled=True, _transcription_state_lock=threading.RLock(),
                           is_transcription_busy=lambda: False)
    c = Commands(host, SimpleNamespace(foreground=lambda: TARGET))
    c.configure(True, True, True, "f8")
    c.assistant.enabled = c.assistant.tasks = True
    monkeypatch.setattr(credential_store, "load_agent_api_key", lambda rid: None)
    monkeypatch.setattr(credential_store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr(credential_store, "gemini_free_confirmed",
                        lambda key: key in ("test-decision-key", "test-agent-key"))
    route = "gemini_free" if source == "decision" else source
    from utils.route_health import SpendLedger
    c.route_health.ledger = SpendLedger(tmp_path / "gemini.db")
    if route == "gemini_paid":
        c.agent_routing["routes"][route].update(enabled=True, paid_opt_in=True)
    if source == "decision":
        c.decision = command_ai.Decision(command_ai.Usage(tmp_path / "decision.db"))
        c.set_decision("test-decision-key", 5, False)
    else:
        c.agent_keys = {route: "test-agent-key"}
    monkeypatch.setattr(c, "effective_agent_route", lambda: route)
    monkeypatch.setattr(c, "effective_agent_route_for_goal", lambda goal: (route, "", True))
    captures, sent = [], []
    monkeypatch.setattr(desk, "prefetch_desktop", lambda *a, **kw: captures.append(1) or True)

    def post(key, path, body, **kwargs):
        assert path.endswith(":generateContent")
        sent.append(json.loads(body)["contents"][0]["parts"])
        result = {"usageMetadata": {"promptTokenCount": 12, "totalTokenCount": 25},
                  "candidates": [{"finishReason": "STOP", "content": {"parts": [
                      {"text": json.dumps(answer('reply "OK"'))}]}}]}
        return 200, json.dumps(result).encode(), {}

    monkeypatch.setattr(task_gemini._POOL, "post", post)
    window = screen(1, "Save", image=Image.new("RGB", (24, 16), "red"))
    desktop_view = _desktop_view(2)
    for mode, expected in [("text", False), ("window", True), ("desktop", True), ("text", False)]:
        assert c.set_gemini_scope(mode)
        assert c.prepare_capture() == (mode == "desktop")
        r = tasks.Runner(c, voice.Request(1, 0., TARGET), "Read the screen")
        assert (r.full_desktop, r.share_image) == (mode == "desktop", expected)
        view = desktop_view if r.full_desktop else window
        task_model.next_turn_for_route(c, route, r.model, "Read the screen", [], view, lambda: True)
        assert any("inlineData" in item for item in sent[-1]) == expected
        assert json.loads(sent[-1][0]["text"])["image_scope"] == mode
        if mode == "window":
            with pytest.raises(Unavailable, match="sharing changed"):
                task_model.next_turn_for_route(c, route, r.model, "Read", [], desktop_view, lambda: True)
    assert len(captures) == 1 and len(sent) == 4
    if route == "gemini_paid":
        assert c.route_health.ledger.snapshot(route, c.agent_routing["routes"][route])["calls"] == 4
    assert c.set_gemini_scope("window")
    c.request = request = voice.Request(2, 0., TARGET)
    assert not c.set_gemini_scope("desktop") and not request.cancelled.is_set()
    assert c.set_gemini_scope("text") and request.cancelled.is_set()
    assert c.set_gemini_scope("desktop")
    c.assistant.off()
    assert not c.assistant.vision and c.assistant.gemini_scope == "text"


@pytest.mark.parametrize("rows,claim,ok", [
    (["Invoice 123 pending"], "Invoice 123 archived", False),
    (["Invoice 123 pending", "Invoice 124 archived"], "Invoice 123 archived", False),
    (["Invoice 123 pending", "Archived"], "Invoice 123 archived", False),
    (["Invoice 123 not archived"], "Invoice 123 archived", False),
    (["Invoice 123 isn't archived"], "Invoice 123 archived", False),
    (["Invoice 123 pending, invoice 124 archived"], "Invoice 123 archived", False),
    (["Invoice 123 pending and invoice 124 archived"], "Invoice 123 archived", False),
    (["Invoice 123 pending. Invoice 124 archived"], "Invoice 123 archived", False),
    (["Invoice 123 pending  Invoice 124 archived"], "Invoice 123 archived", False),
    (["Invoice 123 pending · Invoice 124 archived"], "Invoice 123 archived", False),
    (["Invoice 123 pending 124 archived"], "Invoice 123 archived", False),
    (["Invoice 123 scheduled to be archived"], "Invoice 123 archived", False),
    (["Invoice 123 failed to be archived"], "Invoice 123 archived", False),
    (["Invoice 123 has been archived"], "Invoice 123 archived", True),
    (["Invoice 123 archived. Invoice 124 pending"], "Invoice 123 archived", True),
    (["Invoice 123 pending Invoice 124 archived"], "Invoice 124 archived", True),
    (["Invoice 123 paid Invoice 124 awaiting payment"], "Invoice 123 paid", True),
    (["Order A-794 failed to ship · Order A-795 shipped"], "Order A-795 shipped", True),
    (["Ticket #1 not resolved and Ticket #2 resolved"], "Ticket #2 resolved", True),
    (["Ticket #1 not resolved and Ticket #2 resolved"], "Ticket #1 resolved", False),
    (["Invoice 123 paid, 124 pending"], "Invoice 124 paid", False),
    (["Upload failed to complete"], "Upload complete", False),
    (["Upload will be complete tomorrow"], "Upload complete", False),
    (["Invoice 123 closed"], "Invoice 123 open", False),
    (["Invoice 123 unchanged"], "Invoice 123 updated", False),
    (["Balance −123.50"], "Balance 123.50", False),
    (["Balance -123,50"], "Balance −123.50", True),
    (["Balance 123.50"], "Balance -123,50", False),
    (["Invoice 123 is archived"], "Invoice 123 archived", True),
    (["Invoice 123.25 pending"], "Invoice 123", False),
    (["Order A-723 pending"], "Order A-723 shipped", False),
    (["Item 26 Billing Alerts", "Item 27 Profile"], "Clicked Item 27 Billing Alerts", False),
    (["Order 12 pending"], "Order 12 pending payment confirmed", False),
    (["Invoice 12 pending"], "Invoice 12 pending", True),
    (["Invoice has not been archived"], "Invoice archived", False),
    (["Invoice 123 archived", "Order 456 delivered"], "Invoice 123 archived and Order 456 delivered", True),
    (["Invoice 123 archived", "Order 456 pending"], "Invoice 123 archived and Order 456 delivered", False),
])
def test_completion_binds_identifiers_and_states_to_the_same_result(rows, claim, ok):
    view = screen(1, *rows)
    assert view.corroborates(claim) is ok
    view.prompt.update(controls=[], local_ocr=rows)
    assert view.corroborates(claim) is ok


@pytest.mark.parametrize("rid", ["openai_paid", "gemini_paid"])
@pytest.mark.parametrize("case", ["cancelled", "invalid", "unavailable"])
def test_real_paid_request_is_accounted_before_cancellation_or_action_validation(monkeypatch, tmp_path, rid, case):
    from utils import route_health, task_openai, task_gemini
    cmd = Commands(SimpleNamespace(settings={}), None)
    db = tmp_path / "spend.db"
    if case == "unavailable":
        db.mkdir()
    cmd.route_health.ledger = route_health.SpendLedger(db)
    cmd.agent_keys = {rid: "AIza-synthetic"}
    cmd.openai_key = "sk-synthetic"
    cfg = cmd.agent_routing["routes"][rid]
    cfg.update(enabled=True, paid_opt_in=True, spending_limit_usd=10)
    sent = []
    valid = lambda: not sent or case != "cancelled"

    def post(*args, **kwargs):
        sent.append(1)
        data = ({"usage": {"input_tokens": 100, "output_tokens": 12}, "output_text": "bad response"}
                if rid == "openai_paid" else
                {"usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 4, "thoughtsTokenCount": 8},
                 "candidates": [{"content": {"parts": [{"text": "bad response"}]}}]})
        return 200, json.dumps(data).encode(), {}

    monkeypatch.setattr(task_openai._POOL, "post", post)
    monkeypatch.setattr(task_gemini._POOL, "post", post)
    with pytest.raises((Unavailable, route_health.ProviderError)) as exc:
        task_model.next_turn_for_route(cmd, rid, cfg["model"], "Read", [], screen(1, "Hi"), valid)
    if case == "unavailable":
        assert not sent and exc.value.kind == "ledger_unavailable"
    else:
        ledger = route_health.SpendLedger(db).snapshot(rid, cfg)
        assert len(sent) == ledger["calls"] == 1 and ledger["ledgerAvailable"]
        assert (ledger["inputTokens"], ledger["outputTokens"]) == (100, 12)


def test_v0166_public_tlds_wikipedia_no_review_and_ctrl_t_url_batch_settle(monkeypatch):
    from utils import task_openai
    from utils.freefall.commands import Command

    # 1. Prompt instructions include 1-turn new-tab guidance
    assert "press ctrl+t" in task_openai.OPENAI_INSTRUCTIONS
    assert "press ctrl+t" in task_model.INSTRUCTIONS

    # 2. Clean public TLDs + harmless www./en. subdomains auto-approve when spoken in goal
    wiki_goal = "Open up a new tab and go to Wikipedia"
    for verb, txt in (
        ("open", "https://www.wikipedia.org"),
        ("open", "https://en.wikipedia.org"),
        ("type", "www.wikipedia.org"),
        ("type", "https://www.wikipedia.org"),
    ):
        cmd = Command(verb, {"text": txt}, f'{verb} "{txt}"')
        assert tasks.review_needed(cmd, wiki_goal, None, None, autonomous=True) is False
        assert tasks.review_needed(cmd, wiki_goal, None, None, autonomous=False) is False

    for goal, url in (
        ("Go to BBC", "https://www.bbc.co.uk"),
        ("Open Python", "https://python.org"),
        ("Visit News24", "https://www.news24.co.za"),
        ("Open HuggingFace", "https://huggingface.co"),
    ):
        cmd = Command("open", {"text": url}, f'open "{url}"')
        assert tasks.review_needed(cmd, goal, None, None, autonomous=True) is False

    # 3. Safety gates remain strictly enforced (unrequested domain, IP, port, path/query, consequential)
    for goal, url in (
        (wiki_goal, "https://evil.org"),
        (wiki_goal, "https://wikipedia.org/login?next=/admin"),
        ("Delete my account on Wikipedia", "https://www.wikipedia.org"),
        (wiki_goal, "https://wikipedia.org.attacker.org"),
    ):
        cmd = Command("open", {"text": url}, f'open "{url}"')
        assert tasks.review_needed(cmd, goal, None, None, autonomous=True) is True

    # 4. _batch_foreground waits 0.15s after press ctrl+t so Chrome's new-tab address bar settles
    waits = []
    fake_target = desktop.Target(55, 66, 77, "Chrome")
    runner = object.__new__(tasks.Runner)
    runner.c = SimpleNamespace(desktop=SimpleNamespace(foreground=lambda: fake_target))
    runner.job = SimpleNamespace(cancelled=SimpleNamespace(wait=lambda d: waits.append(d) or False))
    runner.valid = lambda: True
    runner._contact = None
    view = SimpleNamespace(target=fake_target, scope="desktop")
    prev_ctrl_t = Command("press", {"keys": ["control", "t"]}, "press ctrl+t")
    assert runner._batch_foreground(view, prev_ctrl_t) == fake_target
    assert waits == [0.15]

    # 5. Browser URL-navigation settle waits ~1.0s (interruptible) so the new page finishes loading before Turn 2
    settle_waits = []
    runner.autonomous = True
    runner.full_desktop = True
    runner.stage = lambda *a, **kw: None
    runner.observe = lambda: view
    runner.c = SimpleNamespace(desktop=SimpleNamespace(foreground=lambda: fake_target), lock=threading.RLock())
    runner.job = SimpleNamespace(
        cancelled=SimpleNamespace(wait=lambda d: settle_waits.append(d) or False),
        delivered=None,
        changing_window=False,
        target=fake_target,
    )
    runner.settle(Command("press", {"keys": ["return"]}, "press enter"), view, extra_wait=1.0)
    assert settle_waits and settle_waits[0] == 1.0

    # 6. Quoted screen label + neutral location narration corroborates cleanly while staying fail-closed!
    wiki_view = screen(1, "Wikipedia The Free Encyclopedia", "Wikipedia - Google Chrome")
    assert wiki_view.corroborates('"Wikipedia The Free Encyclopedia" is visible in the selected Wikipedia tab.')
    assert wiki_view.corroborates("Wikipedia The Free Encyclopedia is visible in the selected Wikipedia tab.")
    assert not wiki_view.corroborates('"Wikipedia The Free Encyclopedia" is not visible in the selected Wikipedia tab.')
    assert not wiki_view.corroborates('"Wikipedia The Free Encyclopedia" is archived in the Wikipedia tab.')
    assert not wiki_view.corroborates('"Wikipedia The Free Encyclopedia" shows 999 in the Wikipedia tab.')
    assert not screen(1, "EU-West").corroborates('"EU-West" is selected')


def test_v0167_approval_modes_pointer_events_visual_lightbox_save_as_modal_and_run_log(monkeypatch, tmp_path):
    from utils import task_openai
    from utils.freefall.commands import Command

    # 1. Prompt instructions forbid tinkering with already-opened images
    assert "tinkering with an already-opened image" in task_openai.OPENAI_INSTRUCTIONS
    assert "tinkering with an already-opened image" in task_model.INSTRUCTIONS

    # 2. approval_mode == "none" skips review popups AND writes structured agent-runs.jsonl + emits pointer events
    v1 = _desktop_view(1, color="white", label="Delete")
    v2 = _desktop_view(2, color="black", label="Enlarged photo viewer")
    log_path = tmp_path / "agent-runs.jsonl"
    live = _openai_rig(monkeypatch, tmp_path, screens=[v1, v2], replies=[
        dict(answer("click 200 200"), review=True),
        answer('done "Enlarged image viewer is open"'),
    ])
    live.cmd.set_approval_mode("none")
    live.cmd.agent_log_path = log_path
    pointer_events = []
    orig_emit = live.cmd.emit_pointer_event

    def track_emit(pt, kind="click"):
        pointer_events.append((tuple(pt), kind))
        orig_emit(pt, kind)

    monkeypatch.setattr(live.cmd, "emit_pointer_event", track_emit)
    monkeypatch.setattr(v1, "check_pixels", lambda *a, **kw: None)
    monkeypatch.setattr(tasks.screen_vision, "capture", lambda box: Image.new("RGB", (32, 32), "white"))
    monkeypatch.setattr(tasks.Runner, "review", lambda *a, **kw: pytest.fail("none mode must never prompt review"))
    monkeypatch.setattr(win, "click_point", lambda pt, valid, arrived, gesture="click": arrived(pt) or "Click sent")
    monkeypatch.setattr(win, "window_at", lambda pt: (v1.target.hwnd, v1.target.pid, "Chrome", "Wikipedia"))
    live.run("Click to enlarge the photo")
    assert "reports completion" in live.cmd.message
    assert len(pointer_events) >= 1 and pointer_events[0][1] == "click"
    assert live.cmd.snapshot()["pointerEventSeq"] >= 1
    assert live.cmd.snapshot()["pointerKind"] == "click"
    assert live.cmd.snapshot()["approvalMode"] == "none"
    # Persistent JSONL run log flushed with turn telemetry & zero secrets
    assert log_path.is_file()
    logged = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert logged["approval_mode"] == "none" and logged["final_result"] == "done"
    assert len(logged["turns"]) == 1 and logged["turns"][0]["actions"][0]["verb"] == "click"

    # 3. approval_mode == "always" requires review on every ordinary action and rejects multi-step batches
    reviews_seen = []
    live_always = _openai_rig(monkeypatch, tmp_path, screens=[v1, v2], replies=[
        {"action": "click 200 200", "steps": ["press enter"], "expect": "Batch", "review": False, "annotations": []},
        answer("click 200 200"),
        answer('done "Enlarged image viewer is open"'),
    ])
    live_always.cmd.set_approval_mode("always")
    live_always.cmd.agent_log_path = tmp_path / "always-runs.jsonl"
    monkeypatch.setattr(tasks.Runner, "review", lambda self, detail, hit: reviews_seen.append(detail))
    live_always.run("Enlarge the photo")
    assert len(reviews_seen) == 1
    assert "Every action" in live_always.contexts[1]["previous_steps"][0]["observed"]

    # 4. Save As (#32770) same-PID modal dialog after press ctrl+s NEVER aborts batch or act()!
    chrome_main = desktop.Target(500, 999, 10, "Chrome")
    save_as_dlg = desktop.Target(501, 999, 20, "Chrome")
    monkeypatch.setattr("utils.windows_input.get_class_name", lambda h: "#32770" if h == save_as_dlg.hwnd else "Chrome_WidgetWin_1")
    waits = []
    runner = object.__new__(tasks.Runner)
    runner.full_desktop = True
    runner.autonomous = True
    runner.approval_mode = "dangerous"
    runner.c = SimpleNamespace(desktop=SimpleNamespace(foreground=lambda: save_as_dlg))
    runner.job = SimpleNamespace(cancelled=SimpleNamespace(wait=lambda d: waits.append(d) or False))
    runner.valid = lambda: True
    runner._contact = None
    view_main = SimpleNamespace(target=chrome_main, scope="desktop")
    live_fg = runner._batch_foreground(view_main, Command("press", {"keys": ["control", "s"]}, "press ctrl+s"))
    assert live_fg == save_as_dlg and waits == [0.25]
