"""Local Windows screen access and pointer input for a foreground-bound voice request."""
from __future__ import annotations

import ctypes
from ctypes import wintypes as w
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from utils.command_desktop import BROWSERS, _ordinary_process
from utils.command_intents import Unavailable
from utils.freefall.mapping import normalize_absolute
from utils.screen_targets import from_rows, matches, suggestions

BROWSER_APPS = {**BROWSERS, "brave.exe":"Brave", "opera.exe":"Opera", "vivaldi.exe":"Vivaldi",
                "arc.exe":"Arc", "zen.exe":"Zen", "browser.exe":"Browser"}


def reader():
    from utils.config_paths import get_app_base_dir
    return get_app_base_dir() / ("tools/assistant" if getattr(sys, "frozen", False) else "build") / "ScreenReader.exe"


def _default_input_desktop():
    """Verify the active input desktop is 'default' (not UAC/Winlogon/lock screen)."""
    if sys.platform != "win32":
        return True
    user32 = ctypes.windll.user32
    user32.OpenInputDesktop.restype = ctypes.c_void_p
    user32.CloseDesktop.argtypes = [ctypes.c_void_p]
    desktop = user32.OpenInputDesktop(0, False, 0x0001)
    if not desktop:
        return False
    try:
        name = ctypes.create_unicode_buffer(128)
        needed = ctypes.c_ulong()
        user32.GetUserObjectInformationW.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
        ]
        if not user32.GetUserObjectInformationW(desktop, 2, name, ctypes.sizeof(name), ctypes.byref(needed)):
            return False
        return name.value.lower() == "default"
    finally:
        user32.CloseDesktop(desktop)


def protect(window, *, allow_minimized=False):
    if not window or not _default_input_desktop() or not _ordinary_process(window.pid):
        raise Unavailable("Select an ordinary Windows app.")
    pid = w.DWORD()
    user = ctypes.windll.user32
    user.GetWindowThreadProcessId(w.HWND(window.hwnd), ctypes.byref(pid))
    if (pid.value != window.pid or not user.IsWindowVisible(w.HWND(window.hwnd))
            or (not allow_minimized and user.IsIconic(w.HWND(window.hwnd)))):
        raise Unavailable("The window is no longer visible.")


class StaleTarget(Unavailable):
    """A target changed before any action was sent."""


class ReadFailed(Unavailable):
    """A failed accessibility query can still be resolved by local OCR."""


def elements(window, tabs=False):
    protect(window)
    try:
        p = subprocess.run([str(reader()), str(window.hwnd), str(window.pid), "tabs" if tabs else "all"],
                           capture_output=True, stdin=subprocess.DEVNULL, timeout=5,
                           creationflags=subprocess.CREATE_NO_WINDOW, cwd=reader().parent)
        if p.returncode == 2:
            raise Unavailable("Leave the protected field and try again.")
        p.check_returncode()
        return from_rows(window, json.loads(p.stdout.decode("utf-8-sig")))
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise ReadFailed("Windows could not read this app. Try another window.") from None


def _monitor_from_point(x, y):
    u = ctypes.windll.user32
    fn = u.MonitorFromPoint
    try:
        fn.argtypes = [w.POINT, w.DWORD]
        fn.restype = w.HANDLE
    except AttributeError:
        pass
    return fn(w.POINT(int(x), int(y)), 0)


def visible(window, point):
    u = ctypes.windll.user32
    u.WindowFromPoint.restype = w.HWND
    u.WindowFromPoint.argtypes = [w.POINT]
    u.GetAncestor.restype = w.HWND
    if not _monitor_from_point(*point):
        return False
    child = u.WindowFromPoint(w.POINT(*point))
    return bool(child and u.GetAncestor(w.HWND(child), 2) == window.hwnd)


def point_on_monitor(x, y):
    """True when physical virtual-desktop coordinate (x, y) lies on an active monitor."""
    if sys.platform != "win32":
        return True
    return bool(_monitor_from_point(x, y))


def display_rects():
    """Return physical bounds and work areas for every connected monitor."""
    if sys.platform != "win32":
        return []
    import re
    class _Info(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("area", w.RECT), ("work", w.RECT),
                    ("flags", w.DWORD), ("device", w.WCHAR * 32)]
    u = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(w.BOOL, w.HANDLE, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)
    def collect(handle, dc, rect, param):
        info = _Info()
        info.size = ctypes.sizeof(info)
        if not u.GetMonitorInfoW(w.HANDLE(handle), ctypes.byref(info)):
            return False
        suffix = re.search(r"(\d+)$", info.device)
        number = int(suffix[1]) if suffix else len(found) + 1
        found.append(dict(
            number=number,
            rect=[info.area.left, info.area.top, info.area.right, info.area.bottom],
            work=[info.work.left, info.work.top, info.work.right, info.work.bottom],
            primary=bool(info.flags & 1),
        ))
        return True

    if not u.EnumDisplayMonitors(None, None, collect, 0):
        return []
    return sorted(found, key=lambda item: item["number"])


def window_at(point):
    """Return (hwnd, pid, app, title) for the top-level window under physical point, or None."""
    if sys.platform != "win32":
        return None
    from utils.windows_input import get_window_process_name
    u = ctypes.windll.user32
    u.WindowFromPoint.restype = w.HWND
    u.WindowFromPoint.argtypes = [w.POINT]
    u.GetAncestor.restype = w.HWND
    if not _monitor_from_point(point[0], point[1]):
        return None
    child = u.WindowFromPoint(w.POINT(int(point[0]), int(point[1])))
    if not child:
        return None
    root = u.GetAncestor(w.HWND(child), 2) or child
    pid = w.DWORD()
    if not u.GetWindowThreadProcessId(w.HWND(root), ctypes.byref(pid)) or not pid.value:
        return None
    exe = get_window_process_name(int(root))
    app = BROWSER_APPS.get(exe) or exe.removesuffix(".exe") or "Application"
    buf = ctypes.create_unicode_buffer(256)
    u.GetWindowTextW(w.HWND(root), buf, len(buf))
    return int(root), int(pid.value), app, " ".join(buf.value.split())


def visible_matches(query, hits):
    from utils.screen_context import context_match
    if not hits:
        return []
    snapshot = [h for h in hits if visible(h.window, h.center)]
    area = bounds(hits[0].window) if query.position else None
    return context_match(query, snapshot, area)


def locate(active, query, valid, *, scoped=False, decide=None):
    """Prefer the current window, then look across the visible desktop."""
    from concurrent.futures import ThreadPoolExecutor
    from utils.desktop_windows import inventory
    if not active and not query.browser:
        raise Unavailable("Focus a window or name an application.")
    tabs = query.role == "tabitem" and not query.context
    local = []
    if active and (not query.browser or active.app in BROWSER_APPS.values()):
        try:
            local = elements(active, tabs)
        except ReadFailed:
            local = []
        if not valid():
            return []
        hits = visible_matches(query, local)
        if scoped and not hits and valid():
            # Freefall's resolver briefly waits for the accessibility tree to
            # settle after navigation. Only retry observation, never an action.
            time.sleep(.12)
            if valid():
                try:
                    local = elements(active, tabs)
                    hits = visible_matches(query, local)
                except ReadFailed:
                    local = []
        if len(hits) == 1:
            return hits
        if decide and local and not query.position and valid():
            from utils.screen_context import shortlist
            candidates = shortlist(query, hits or [h for h in local if visible(h.window, h.center)])
            if candidates and (chosen := decide(candidates)) is not None:
                return [chosen]
        if hits:
            return hits

    def similar():
        return [h for h in suggestions(query, local) if valid() and visible(h.window, h.center)]

    if scoped or query.context or query.position or not valid():
        return similar()
    windows, _ = inventory(active)
    candidates = [w for w in windows if not w.minimized and w.target != active and
                  (not query.browser or w.target.app in BROWSER_APPS.values())]

    def inspect(row):
        if not valid():
            return []
        try:
            hits = visible_matches(query, elements(row.target, tabs))
            return hits
        except Unavailable:
            return []

    # UIA bridges run outside the application. Limit simultaneous processes.
    with ThreadPoolExecutor(max_workers=3) as executor:
        return [hit for group in executor.map(inspect, candidates) for hit in group] or similar()


def bounds(window):
    protect(window)
    r = w.RECT()
    # Prefer DWM extended frame bounds on Windows 10/11 to avoid the 7 px
    # invisible resize shadow that GetWindowRect includes on left/right/bottom.
    dwm_ok = False
    if sys.platform == "win32":
        try:
            dwm_ok = (ctypes.windll.dwmapi.DwmGetWindowAttribute(
                w.HWND(window.hwnd), 9, ctypes.byref(r), ctypes.sizeof(r)
            ) == 0 and r.right > r.left and r.bottom > r.top)
        except (AttributeError, OSError):
            dwm_ok = False
    if not dwm_ok:
        u = ctypes.windll.user32
        if not u.GetWindowRect(w.HWND(window.hwnd), ctypes.byref(r)):
            raise Unavailable("Window bounds unavailable.")
    x, y, width, height = virtual_screen()
    box = max(r.left,x), max(r.top,y), min(r.right,x+width), min(r.bottom,y+height)
    if box[2] <= box[0] or box[3] <= box[1]:
        raise Unavailable("Window outside the desktop.")
    return box


def virtual_screen():
    return tuple(ctypes.windll.user32.GetSystemMetrics(i) for i in (76,77,78,79))


def cursor():
    p = w.POINT()
    if not ctypes.windll.user32.GetCursorPos(ctypes.byref(p)):
        raise Unavailable("Pointer unavailable.")
    return p.x, p.y


def _input(*events):
    from utils.windows_input import INPUT, MOUSEINPUT, _send_input
    packet = (INPUT * len(events))()
    for slot, (flags, x, y) in zip(packet, events):
        slot.type = 0
        slot.union.mi = MOUSEINPUT(x, y, 0, flags, 0, 0)
    return _send_input(len(packet), packet, ctypes.sizeof(INPUT))


def _free():
    return not any(ctypes.windll.user32.GetAsyncKeyState(k) & 0x8000 for k in (1,2,4,16,17,18,91,92))


def _near(a, b, margin):
    return max(abs(a[0]-b[0]), abs(a[1]-b[1])) <= margin


def _wait_for_motion(origin, expected, valid):
    """Windows can deliver SendInput after the next timer tick on busy desktops."""
    until = time.monotonic() + .09
    while True:
        actual = cursor()
        if _near(expected, actual, 1):
            return
        if not _near(origin, actual, 2):
            raise Unavailable("Pointer moved during the request.")
        if not valid() or time.monotonic() >= until:
            raise Unavailable("Windows did not finish moving the pointer.")
        time.sleep(.004)


def glide(end, valid):
    """Move the real pointer. The click-through companion follows on Qt's UI thread."""
    start = cursor()
    screen = virtual_screen()
    prev = start
    started = time.monotonic()
    while True:
        t = min(1., (time.monotonic() - started)/.24)
        eased = 1 - (1-t)**3
        pos = tuple(round(a+(b-a)*eased) for a,b in zip(start,end))
        if not _near(prev, cursor(), 5):
            raise Unavailable("Pointer moved during the request.")
        if not _free():
            raise Unavailable("Release the mouse buttons and modifier keys.")
        if not valid():
            raise Unavailable("Window changed during pointer movement.")
        # A diagonal path between offset monitors can cross empty virtual space.
        # Only send coordinates on physical displays, jumping across gaps.
        if t == 1. or _monitor_from_point(*pos):
            dx, dy = normalize_absolute(*pos, *screen)
            if _input((0xC001, dx, dy)) != 1:
                raise Unavailable("Pointer movement failed.")
            _wait_for_motion(prev, pos, valid)
            prev = pos
        if t == 1.:
            return
        time.sleep(.012)


def unchanged(hit):
    if hit.source == "Windows":
        # Hover may reveal a tooltip or change another sibling while gliding.
        # Compare the target's identity, placement and interaction, not the whole tree.
        rows = elements(hit.window, hit.role == "tabitem" and not (hit.parent or hit.owner))
        def identity(h):
            return (h.identity, h.role, h.name, h.raw_name, h.automation, h.owner, h.parent,
                    h.rect, h.method, h.selected, h.state, h.layer, h.needs_review)
        key = identity(replace(hit, suggestion=False))
        return sum(identity(h) == key for h in rows) == 1
    from utils.screen_vision import same_pixels
    return same_pixels(hit)


def numbered(window, valid):
    from utils.opensky.numbers import layout
    rect = bounds(window)
    rows = elements(window)
    if not valid():
        raise Unavailable("Selection cancelled.")
    scale = (ctypes.windll.user32.GetDpiForWindow(w.HWND(window.hwnd)) or 96) / 96
    from utils.screen_context import interactive
    items = [h for h in rows if interactive(h) and visible(window, h.center)]
    return layout(items, rect, scale, all_pages=True)


def _activate(hit):
    payload = dict(id=hit.identity, name=hit.name if hit.raw_name is None else hit.raw_name, role=hit.role, state=hit.state,
                   method=hit.method, parent=hit.raw_parent or hit.parent, rect=hit.rect,
                   automation=hit.automation, owner=hit.owner)
    try:
        result = subprocess.run([str(reader()), str(hit.window.hwnd), str(hit.window.pid), "activate"],
                                input=json.dumps(payload).encode()+b"\n", capture_output=True,
                                creationflags=subprocess.CREATE_NO_WINDOW, cwd=reader().parent, timeout=5)
        if result.returncode:
            raise Unavailable("Windows declined activation. Check the current control.")
    except (subprocess.SubprocessError, OSError):
        # Do not fall back to pointer input after an uncertain invocation.
        raise Unavailable("Activation unconfirmed. Check the app before trying again.") from None


def _outcome(hit, native):
    if hit.state is not None or hit.role == "tabitem":
        for delay in (.10, .18):
            time.sleep(delay)
            try:
                rows = elements(hit.window, hit.role == "tabitem")
            except Unavailable:
                break
            observed = next((h for h in rows if h.identity == hit.identity and h.role == hit.role
                             and (hit.role == "tabitem" or (h.parent, h.name) == (hit.parent, hit.name))), None)
            if not observed:
                break
            if observed.role == "tabitem" and observed.selected:
                return "Verified · Tab selected"
            if observed.role in ("radiobutton", "listitem") and observed.state is True:
                return "Verified · Selected"
            if observed.state is not None and observed.state != hit.state:
                if observed.role in ("treeitem", "menuitem"):
                    return "Verified · Expanded" if observed.state else "Verified · Collapsed"
                return "Verified · On" if observed.state else "Verified · Off"
        return "Activation sent · Check the result"
    return "Click sent · Native button" if native else "Click sent"


def dispatch(hit, valid, arrived, gesture="click"):
    window = hit.window
    dest = hit.center
    protect(window)
    if not valid() or not visible(window, dest):
        raise Unavailable("The target is covered or has moved.")
    glide(dest, valid)
    if not valid() or not unchanged(hit):
        raise StaleTarget("The target changed. Try again.")
    protect(window)
    if not (_free() and _near(cursor(), dest, 1) and visible(window, cursor()) and valid()):
        raise Unavailable("Pointer or target changed.")
    arrived(dest)
    if not valid():
        raise Unavailable("Cancelled.")
    # SelectionItem.Select can highlight a list row without changing its current
    # index or notifying click listeners. A spoken click must do both.
    if (gesture == "click" and hit.role != "listitem" and hit.method in ("invoke", "select", "toggle") and
            ctypes.windll.user32.GetForegroundWindow() == window.hwnd):
        _activate(hit)
        return _outcome(hit, True)
    down, up = (8, 16) if gesture == "right click" else (2, 4)
    packets = [(down, 0, 0), (up, 0, 0)] * (2 if gesture == "double click" else 1)
    sent = _input(*packets)
    if sent != len(packets):
        if sent % 2:
            _input((up, 0, 0))
        raise Unavailable("Click incomplete. Check the screen.")
    if gesture != "click":
        return gesture.capitalize() + " sent"
    return _outcome(hit, False)


def click_point(point, valid, arrived, gesture="click"):
    """Click an arbitrary physical desktop coordinate on any active monitor."""
    dest = (int(point[0]), int(point[1]))
    if not point_on_monitor(*dest):
        raise Unavailable("Point is outside every connected monitor.")
    if sys.platform == "win32":
        if not _default_input_desktop():
            raise Unavailable("Protected desktop. No action taken.")
        owner = window_at(dest)
        if owner and not _ordinary_process(owner[1]):
            raise Unavailable("Cannot click an elevated or protected window.")
    if not valid():
        raise Unavailable("Cancelled.")
    glide(dest, valid)
    if not (_free() and _near(cursor(), dest, 1) and point_on_monitor(*cursor()) and valid()):
        raise Unavailable("Pointer or target changed.")
    arrived(dest)
    if not valid():
        raise Unavailable("Cancelled.")
    down, up = (8, 16) if gesture == "right click" else (2, 4)
    packets = [(down, 0, 0), (up, 0, 0)] * (2 if gesture == "double click" else 1)
    sent = _input(*packets)
    if sent != len(packets):
        if sent % 2:
            _input((up, 0, 0))
        raise Unavailable("Click incomplete. Check the screen.")
    return gesture.capitalize() + " sent"


def scroll(window, action, valid, arrived, *, point=None, ticks=3):
    from utils.windows_input import INPUT, MOUSEINPUT, _send_input
    left, top, right, bottom = bounds(window)
    dest = point or ((left+right)//2, (top+bottom)//2)
    if not 1 <= ticks <= 8 or not visible(window, dest) or not valid():
        raise Unavailable("Window is covered.")
    glide(dest, valid)
    if sys.platform == "win32":
        # Allow Chrome/Chromium hover tracking to settle so wheel ticks aren't double-counted.
        time.sleep(.06)
    protect(window)
    if not (_free() and _near(cursor(), dest, 1) and visible(window, cursor()) and valid()):
        raise Unavailable("Scroll interrupted.")
    from utils.screen_vision import capture
    from utils.opensky.outcome import scroll_moved
    box = (max(left, dest[0]-420), max(top, dest[1]-420),
           min(right, dest[0]+420), min(bottom, dest[1]+420))
    vertical = action in ("scroll up", "scroll down")
    try:
        before = capture(box) if vertical else None
    except OSError:
        before = None
    event = INPUT()
    event.type = 0
    if vertical:
        delta = ticks * (120 if action == "scroll up" else -120)
        flag = 0x0800
    else:
        delta = ticks * (120 if action == "scroll right" else -120)
        flag = 0x01000
    event.union.mi = MOUSEINPUT(0, 0, delta, flag, 0, 0)
    arrived(dest)
    if not valid() or _send_input(1, ctypes.byref(event), ctypes.sizeof(INPUT)) != 1:
        raise Unavailable("Scroll interrupted.")
    if before is not None:
        time.sleep(.24)
        try:
            if valid() and scroll_moved(before, capture(box), action == "scroll down"):
                return "Verified · Scrolled"
        except OSError:
            pass
    return "Scroll sent"
