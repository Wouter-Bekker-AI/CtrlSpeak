"""Privacy and freshness regressions. No live desktop, credentials or network."""
from types import SimpleNamespace
import json
import threading
import weakref

import pytest
from PIL import Image

from utils import (command_desktop, desktop_windows, screen_privacy, screen_vision,
                   screen_windows as win, task_desktop as desk, task_model)
from utils.command_intents import Unavailable
from utils.screen_targets import Query
from utils.voice_commands import Commands

pytestmark = pytest.mark.core_headless
Target = command_desktop.Target
ACTIVE = Target(101, 11, 12, "Editor")
VAULT = Target(102, 22, 23, "Chrome")
DISPLAY = desktop_windows.Display(1, (-320, 0, 320, 240), True)
BG = (255, 250, 241)
MASK = (18, 22, 30)
SECRET = "sk-proj-" + "X" * 40


@pytest.fixture
def desktop(monkeypatch):
    desk._clear_prefetched()
    ui = SimpleNamespace(ordinary=[desktop_windows.Window(ACTIVE, "Scratchpad", DISPLAY, False)],
                         elevated=[desktop_windows.Window(VAULT, "Password Manager · private", DISPLAY, False)])
    monkeypatch.setattr(win, "_default_input_desktop", lambda: True)
    original_capture = screen_vision.capture_desktop
    monkeypatch.setattr(screen_vision, "capture_desktop", lambda rows: original_capture(rows))
    monkeypatch.setattr(win, "virtual_screen", lambda: (-320, 0, 640, 240))
    monkeypatch.setattr(win, "display_rects", lambda: [{"number": 1, "primary": True, "rect": [-320, 0, 320, 240]}])
    monkeypatch.setattr(win, "bounds", lambda target: (-320, 0, 320, 240))
    monkeypatch.setattr(win, "redaction_bounds", lambda target: (-290, 25, -140, 200))
    monkeypatch.setattr(win, "elements", lambda target: [])
    monkeypatch.setattr(win, "focused_element", lambda target: ("mocked", "edit"))
    monkeypatch.setattr(desk, "_is_zoomed", lambda hwnd: False)
    monkeypatch.setattr(desk.command_desktop, "foreground", lambda: ACTIVE)
    monkeypatch.setattr(screen_vision, "capture", lambda box: Image.new("RGB", (box[2]-box[0], box[3]-box[1]), BG))
    monkeypatch.setattr(desktop_windows, "inventory_with_elevated", lambda target: (ui.ordinary, ui.elevated, [DISPLAY]))
    yield ui
    desk._clear_prefetched()


@pytest.mark.parametrize("scope", ["desktop", "local", "warm"])
def test_elevated_vault_masked_before_ocr_and_image_upload(desktop, monkeypatch, scope):
    seen = []
    monkeypatch.setattr(screen_vision, "read_text", lambda image: seen.append(image.getpixel((70, 60))) or [])
    if scope == "warm":
        assert desk.prefetch_desktop(ACTIVE, sync=True)
    view = desk.observe(1, ACTIVE, "Find a button", True, lambda: True, ocr=True,
                        full_desktop=scope != "local", use_prefetch=scope == "warm")
    assert seen == [MASK]
    assert view.image.getpixel((70, 60)) == MASK
    assert view.image.getpixel((10, 50)) == BG
    assert "Password Manager" not in repr(view.prompt)
    assert "private" not in repr(view.prompt)


def test_visual_fallback_masks_vault_before_gemini_and_local_ocr(desktop, monkeypatch):
    seen = []
    monkeypatch.setattr(screen_vision, "read_text", lambda image: seen.append(image.getpixel((70, 60))) or [])
    monkeypatch.setattr(screen_vision, "visual_box",
                        lambda selector, image, *a: seen.append(image.getpixel((70, 60))))
    assert screen_vision.locate(ACTIVE, Query("gear"), lambda: True, object()) == []
    assert seen == [MASK, MASK]


def test_focus_on_protected_field_prevents_fallback_and_task_upload(desktop, monkeypatch):
    def deny(*args):
        raise win.ProtectedField("Protected field")
    monkeypatch.setattr(win, "elements", deny)
    monkeypatch.setattr(win, "focused_element", deny)
    monkeypatch.setattr(screen_vision, "read_text", lambda image: [])
    monkeypatch.setattr(screen_vision, "visual_box", lambda *_: pytest.fail("cannot upload a password field"))
    with pytest.raises(win.ProtectedField):
        screen_vision.locate(ACTIVE, Query("gear"), lambda: True, object())
    with pytest.raises(win.ProtectedField):
        desk.observe(1, ACTIVE, "Find a button", True, lambda: True, full_desktop=True)


def test_active_browser_vault_does_not_contribute_labels(desktop, monkeypatch):
    desktop.ordinary[0] = desktop_windows.Window(ACTIVE, "1Password – private vault", DISPLAY, False)
    monkeypatch.setattr(win, "elements", lambda target: pytest.fail("no protected UIA labels"))
    assert not desk.prefetch_desktop(ACTIVE, sync=True)
    view = desk.observe(1, ACTIVE, "Find a button", True, lambda: True, full_desktop=True)
    assert view.prompt["app"] == "" and not view.prompt["controls"]
    assert not view.prompt["open_apps"] and not view.prompt["open_windows"]
    assert "private" not in repr(view.prompt)
    with pytest.raises(Unavailable):
        screen_vision.locate(ACTIVE, Query("gear"), lambda: True, object())


def test_missing_and_moving_vault_rectangles_never_pass_raw_frame(desktop, monkeypatch):
    monkeypatch.setattr(win, "redaction_bounds", lambda t: (_ for _ in ()).throw(Unavailable("gone")))
    with pytest.raises(Unavailable, match="Cannot mask"):
        screen_vision.capture_desktop(desktop.elevated)
    changes = iter([(20, 10, 80, 60), (40, 10, 100, 100)])
    monkeypatch.setattr(win, "redaction_bounds", lambda t: next(changes))
    with pytest.raises(Unavailable, match="moved"):
        screen_vision.capture_desktop(desktop.elevated)


def test_cancelled_worker_cannot_revive_a_prefetched_frame(desktop, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = screen_vision.capture_desktop
    def delayed(rows):
        entered.set()
        assert release.wait(2)
        return original(rows)
    monkeypatch.setattr(screen_vision, "capture_desktop", delayed)
    commands = Commands(SimpleNamespace(settings={}), SimpleNamespace())
    worker = threading.Thread(target=desk.prefetch_desktop, args=(ACTIVE,), kwargs={"sync": True})
    worker.start()
    try:
        assert entered.wait(2)
        commands.cancel()
    finally:
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    assert desk._PREFETCH_STATE is None


def test_unused_capture_expires_and_old_timer_cannot_evict_new_frame(desktop, monkeypatch):
    callbacks = []
    def timer(delay, callback, args):
        assert 0 < delay <= desk.SPECULATIVE_TTL_S
        return SimpleNamespace(start=lambda: callbacks.append(lambda: callback(*args)))
    monkeypatch.setattr(desk.threading, "Timer", timer)
    assert desk.prefetch_desktop(ACTIVE, sync=True)
    old = weakref.ref(desk._PREFETCH_STATE["raw"])
    desk._clear_prefetched()
    assert old() is None
    assert desk.prefetch_desktop(ACTIVE, sync=True)
    callbacks[0]()
    assert desk._PREFETCH_STATE is not None
    callbacks[1]()
    assert desk._PREFETCH_STATE is None


def test_prefetch_rejects_foreground_pid_reuse_and_new_dialog(desktop):
    assert desk.prefetch_desktop(ACTIVE, sync=True)
    assert desk.consume_prefetched(Target(ACTIVE.hwnd, 666, ACTIVE.focus, "Editor")) is None
    assert desk.prefetch_desktop(ACTIVE, sync=True)
    desktop.ordinary.append(desktop_windows.Window(Target(103, 11, 8, "Editor"), "Save as", DISPLAY, False))
    assert desk.consume_prefetched(ACTIVE) is None
    assert desk.prefetch_desktop(ACTIVE, sync=True)
    assert desk.consume_prefetched(None) is None


def test_sensitive_context_removed_before_planning_and_retention(monkeypatch):
    commands = Commands(SimpleNamespace(settings={}), SimpleNamespace())
    commands.task_provider = "openai"
    commands.openai_key = "test-synthetic"
    commands.record_conversation(goal="Previous " + SECRET, kind="paused", reply="Remember " + SECRET,
                                 steps=[dict(action='type "' + SECRET + '"', observed="token")])
    assert SECRET not in repr(commands.conversation)
    captured = []
    monkeypatch.setattr(task_model.task_openai, "next_action",
                        lambda key, model, context, *a: captured.append(context)
                        or dict(action='reply "Hidden"', expect="", review=False))
    view = SimpleNamespace(prompt={"controls": [{"label": SECRET}]}, image=None)
    task_model.next_turn(commands, "Which token " + SECRET, [{"action": SECRET}], view, lambda: True, notes=[SECRET])
    assert SECRET not in captured[0] and "[credential hidden]" in captured[0]
    assert json.loads(captured[0])["current_screen"]["controls"][0]["label"] == "[credential hidden]"
    assert view.prompt["controls"][0]["label"] == SECRET
    commands.set_task_provider("helium")
    assert commands.conversation_context() is None


@pytest.mark.parametrize("sample", [
    "passcode=123456", 'api_key: "not-a-real-key"', "Bearer " + "A"*23, "ghp_" + "b"*34,
])
def test_scrub_high_confidence_credentials_without_filtering_normal_tasks(sample):
    assert screen_privacy.scrub(sample) == "[credential hidden]"
    clean = "Where can I add my API key? Find invoice INV-4381-302."
    assert screen_privacy.scrub(clean) == clean


def test_auto_cannot_switch_provider_mid_task_or_reuse_another_providers_history(monkeypatch):
    commands = Commands(SimpleNamespace(settings={}), SimpleNamespace())
    commands.openai_key = "synthetic"
    commands.record_conversation(goal="Private to first engine", kind="question", reply="Continue?")
    commands.request = SimpleNamespace(task=SimpleNamespace(provider="openai"))
    commands.planner = "synthetic-cli"
    monkeypatch.setattr(commands, "openai_tasks_ready", lambda **kwargs: False)
    monkeypatch.setattr(task_model, "_subscription", lambda *args: pytest.fail("cross-provider request"))
    assert commands.conversation_context() is None
    assert not commands.conversation.active()
    with pytest.raises(Unavailable, match="engine changed"):
        task_model.next_turn(commands, "Continue", [], SimpleNamespace(prompt={}, image=None), lambda: True)



@pytest.mark.parametrize("value", [
    "https://user:masked-example@example.com/link", "https://example.com/?access_token=masked-example",
    "https://example.com/index?x=4&sig=masked-example", "https://example.com/?token=masked-example#link",
])
def test_credentials_in_urls_are_filtered_before_model_or_conversation(value):
    assert "masked-example" not in screen_privacy.scrub(value)
    assert screen_privacy.scrub("https://example.com/search?q=furniture") == "https://example.com/search?q=furniture"


@pytest.mark.parametrize("edge", [1600, 2048, 2560])
def test_pace_change_never_bypasses_prefetch_mask_or_enlarges_small_outputs(desktop, edge):
    assert desk.prefetch_desktop(ACTIVE, sync=True, overview_edge=1600)
    view = desk.observe(1, ACTIVE, "Show me the button", True, lambda: True, full_desktop=True,
                        use_prefetch=True, overview_edge=edge)
    assert view.image.size == view.raw_image.size == (640, 240)
    assert view.image.getpixel((70, 60)) == MASK
    assert "Password Manager" not in repr(view.prompt)
    assert desk.consume_prefetched(ACTIVE) is None
