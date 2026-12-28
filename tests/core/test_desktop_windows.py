"""Local window routing and physical display geometry. No input or model calls."""
from types import SimpleNamespace

import pytest

from utils import desktop_windows as desktop
from utils import screen_windows as win
from utils.command_desktop import Target
from utils.command_intents import Unavailable
from utils.command_workflows import Workflows
from utils.screen_targets import Hit, interpret
from utils.window_intents import Scope, WindowCommand, pointer_request, scoped_control, window_command

pytestmark = pytest.mark.core_headless

main = desktop.Display(1, (0, 0, 1920, 1040), True)
left = desktop.Display(2, (-2560, -360, 0, 1040))
above = desktop.Display(4, (0, -1200, 1920, -40))
active = Target(1, 11, 7, "Notepad")
notes = desktop.Window(active, "July notes - Notepad", main, False)
ledger = desktop.Window(Target(2, 22, 0, "Notepad"), "April ledger - Notepad", left, True)
other = desktop.Window(Target(3, 33, 0, "Obsidian"), "Budget review", above, False)
windows, displays = [notes, ledger, other], [main, left, above]


@pytest.mark.parametrize("text,action,source,screen,destination,placement", [
    ("Minimize this window", "minimize", "this", "", "", ""),
    ("Minimise the April Ledger window on my second monitor.", "minimize", "april ledger", "2", "", ""),
    ("Maximise Notepad", "maximize", "notepad", "", "", ""),
    ("Restore it", "restore", "it", "", "", ""),
    ("Move it to monitor two", "move", "it", "", "2", ""),
    ("Move my Outlook window on screen two to the right half of monitor one", "move", "outlook", "2", "1", "right"),
    ("Move Notepad to the left screen", "move", "notepad", "", "left", ""),
    ("Snap this window to the left", "move", "this", "", "", "left"),
    ("Move it to my other screen", "move", "it", "", "other", ""),
    ("Move it to the top half of the primary display", "move", "it", "", "primary", "top"),
    ("Bring Budget Review to the front", "focus", "budget review", "", "", ""),
    ("Switch to the April Ledger window", "focus", "april ledger", "", "", ""),
])
def test_window_phrases(text, action, source, screen, destination, placement):
    assert window_command(text) == WindowCommand(action, Scope(source, screen), destination, placement)


@pytest.mark.parametrize("text", ["Don't minimize Outlook", "Move this window to screen two then close it",
                                 "Do not restore it", "Click the minimize button", "Switch to next tab",
                                 "Go to the YouTube tab", "Move it to nowhere", "Move to next tab"])
def test_no_unintended_window_operation(text):
    assert window_command(text) is None


@pytest.mark.parametrize("text,control,name,screen", [
    ("Click Save in April Ledger", "click save", "april ledger", ""),
    ("Scroll down in Obsidian", "scroll down", "obsidian", ""),
    ("In Notepad on screen two, click File", "click file", "notepad", "2"),
    ("Look at the Teams window and click on the Calendar button", "click on the calendar button", "teams", ""),
    ("On the left monitor click the Play button", "click the play button", "", "left"),
    ("Right-click Cloud in File Explorer", "right-click cloud", "file explorer", ""),
    ("Click File in Notepad on display 2", "click file", "notepad", "2"),
])
def test_app_scope_is_separate_from_labels(text, control, name, screen):
    assert scoped_control(text) == (control, Scope(name, screen))


def test_pointing_clicks_and_workflow_preview():
    assert pointer_request("Double-click Tasks") == ("double click", "click tasks")
    assert pointer_request("Please right click Tasks") == ("right click", "click tasks")
    assert Workflows().practice("Move Notepad to screen 2") == "Move notepad to display 2 · Preview only"
    assert "in notepad" in Workflows().practice("Click File in Notepad")
    assert "No match" in Workflows().practice("Do not minimize Chrome")


def test_disambiguate_by_screen_title_and_process():
    def match(name="", screen="", previous=None):
        return desktop.resolve(Scope(name, screen), active, windows, displays, previous)
    assert match() == [notes]
    assert match("notepad") == [notes, ledger]
    assert match("notepad", "left") == [ledger]
    assert match("notepad", "2") == [ledger]
    assert match("review") == [other]
    assert match("obsidian") == [other]
    assert match("note") == []
    assert match("it", previous=ledger.target) == [ledger]
    assert match("it", previous=Target(2, 99, 0, "Notepad")) == []
    assert match("notepad", "4") == []
    assert match("", "top") == [other]


def test_selection_and_geometry_across_unequal_negative_monitors():
    assert desktop.select_display(displays, "4", main) == above
    assert desktop.select_display(displays, "primary", left) == main
    assert desktop.select_display([main, left], "other", main) == left
    with pytest.raises(Unavailable):
        desktop.select_display(displays, "other", main)
    with pytest.raises(Unavailable):
        desktop.select_display(displays, "3", main)
    assert desktop.placement((0, 0, 800, 600), main, left, "right") == (-1280, -360, 0, 1040)
    assert desktop.placement((0, 0, 800, 600), main, above, "center") == (560, -920, 1360, -320)
    assert desktop.placement((-2560, -360, 0, 1040), left, main, "") == main.work
    assert desktop.placement((1120, 440, 1920, 1040), main, left, "") == (-800, 440, 0, 1040)


def test_generic_cross_application_control_and_explicit_scope(monkeypatch):
    wanted = Hit(other.target, "button", "Violet", (-1510, 119, 80, 40), "1")
    monkeypatch.setattr(desktop, "inventory", lambda active: (windows, displays))
    monkeypatch.setattr(win, "visible", lambda *args: True)
    monkeypatch.setattr(win, "elements", lambda window, tabs: [wanted] if window == other.target else [])
    q = interpret("Click Violet")
    assert win.locate(active, q, lambda: True) == [wanted]
    assert win.locate(active, q, lambda: True, scoped=True) == []
    assert win.locate(active, q, lambda: False) == []


def test_stale_window_or_cancel_cannot_be_moved(monkeypatch):
    monkeypatch.setattr(win, "protect", lambda *args, **kwargs: None)
    monkeypatch.setattr(desktop, "monitors", lambda: {1: main})
    monkeypatch.setattr(desktop, "_title", lambda hwnd: "Another document")
    with pytest.raises(Unavailable, match="changed"):
        desktop.validate(notes)
    monkeypatch.setattr(desktop, "validate", lambda row: displays)
    monkeypatch.setattr(desktop.ctypes, "windll", SimpleNamespace(user32=None), raising=False)
    with pytest.raises(Unavailable, match="interrupted"):
        desktop.operate(notes, window_command("Minimize"), lambda: False, lambda: True, lambda: active)


@pytest.mark.parametrize("adjust_size", [True, False])
def test_move_to_second_screen_through_native_adapter(monkeypatch, adjust_size):
    moves = []
    rect = [100, 50, 1100, 850]

    def move(hwnd, behind, x, y, width, height, flags):
        assert hwnd.value == active.hwnd and flags & 0x10
        moves.append((x, y, width, height))
        if adjust_size and len(moves) == 1:
            width = width * 3 // 4
        rect[:] = x, y, x + width, y + height
        return 1

    adapter = SimpleNamespace(SetWindowPos=move, IsIconic=lambda _: False, IsZoomed=lambda _: False)
    monkeypatch.setattr(desktop.ctypes, "windll", SimpleNamespace(user32=adapter), raising=False)
    monkeypatch.setattr(win, "protect", lambda *a, **k: None)
    monkeypatch.setattr(desktop, "_monitor", lambda hwnd: 2 if moves else 1)
    monkeypatch.setattr(desktop, "monitors", lambda: {1: main, 2: left})
    monkeypatch.setattr(desktop, "_rect", lambda hwnd: tuple(rect))
    monkeypatch.setattr(desktop, "_title", lambda hwnd: notes.title)
    monkeypatch.setattr(desktop, "_cloaked", lambda hwnd: False)
    outcome = desktop.operate(notes, window_command("Move this window to the left half of display 2"),
                              lambda: True, lambda: True, lambda: active)
    assert len(moves) == (2 if adjust_size else 1)
    assert rect == [-2560, -360, -1280, 1040]
    assert outcome == "Verified · Moved to screen 2"


def test_spoken_app_name_and_relative_size():
    aurora = desktop.Window(Target(77, 15, 0, "ctrlspeak"), "CtrlSpeak 0.15.8 · Aurora Glass", left, False)
    task = window_command("Could you please minimize the Control Speak window?")
    assert desktop.resolve(task.source, active, windows+[aurora], displays) == [aurora]
    task = window_command("Make this window slightly bigger")
    assert task.action == "resize" and task.placement == "bigger"
    x, y, right, bottom = desktop.relative_bounds((-1000, 0, 0, 800), left.work, task.placement)
    assert x < -1000 and right == 0 and bottom-y > 800
    assert desktop.relative_bounds((0, 0, 800, 640), main.work, "narrower") == (48, 0, 752, 640)


def test_inventory_with_elevated_separates_ordinary_and_admin_windows(monkeypatch):
    import sys

    # Non-win32 returns empty 3-tuple safely
    with monkeypatch.context() as m:
        m.setattr(desktop.sys, "platform", "linux")
        assert desktop.inventory_with_elevated(None) == ([], [], [])

    if sys.platform != "win32":
        return

    # On Win32, ordinary PIDs stay in ordinary list and elevated PIDs are exposed read-only in elevated list
    fake_windows = [
        (101, 10, "Notes - Notepad", "notepad.exe"),
        (202, 20, "Task Manager", "taskmgr.exe"),
    ]
    by_hwnd = {hwnd: (pid, title, exe) for hwnd, pid, title, exe in fake_windows}

    class FakeUser32:
        def EnumWindows(self, cb, lparam):
            for hwnd, _pid, _title, _exe in fake_windows:
                cb(hwnd, lparam)
            return 1

        def IsWindowVisible(self, h):
            return 1

        def GetWindowLongW(self, h, idx):
            return 0

        def GetWindowThreadProcessId(self, h, pid_ptr):
            pid_ptr._obj.value = by_hwnd[int(h.value)][0]
            return 1

        def IsIconic(self, h):
            return 0

    from utils import windows_input
    monkeypatch.setattr(desktop.ctypes, "windll", SimpleNamespace(user32=FakeUser32()), raising=False)
    monkeypatch.setattr(desktop, "monitors", lambda: {1: main})
    monkeypatch.setattr(desktop, "_monitor", lambda hwnd: 1)
    monkeypatch.setattr(desktop, "_title", lambda hwnd: by_hwnd[int(hwnd)][1])
    monkeypatch.setattr(desktop, "_cloaked", lambda hwnd: False)
    monkeypatch.setattr(windows_input, "get_class_name", lambda hwnd: "AppClass")
    monkeypatch.setattr(windows_input, "get_window_process_name", lambda hwnd: by_hwnd[int(hwnd)][2])
    monkeypatch.setattr(win, "_ordinary_process", lambda pid: pid == 10)

    ordinary, elevated, disp = desktop.inventory_with_elevated(None)
    assert [r.target.app for r in ordinary] == ["Notepad"]
    assert [r.target.app for r in elevated] == ["taskmgr"]
    assert disp == [main]

    # Legacy inventory() continues returning ONLY ordinary windows (fail-closed!)
    legacy_windows, legacy_disp = desktop.inventory(None)
    assert [r.target.app for r in legacy_windows] == ["Notepad"]
    assert legacy_disp == [main]
