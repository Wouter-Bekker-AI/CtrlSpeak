"""Local Windows screen access and pointer input for a foreground-bound voice request."""
from __future__ import annotations

import ctypes
from ctypes import wintypes as w
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from utils.command_desktop import Target, BROWSERS, _ordinary_process
from utils.command_intents import Unavailable
from utils.freefall.mapping import normalize_absolute
from utils.screen_targets import from_rows, matches

BROWSER_APPS = {**BROWSERS, "brave.exe":"Brave", "opera.exe":"Opera", "vivaldi.exe":"Vivaldi",
                "arc.exe":"Arc", "zen.exe":"Zen", "browser.exe":"Browser"}


def reader():
    from utils.config_paths import get_app_base_dir
    return get_app_base_dir() / ("tools/assistant" if getattr(sys, "frozen", False) else "build") / "ScreenReader.exe"


def protect(window, *, allow_minimized=False):
    from utils.dictation_integration import desktop_target
    if not window or not desktop_target() or not _ordinary_process(window.pid):
        raise Unavailable("Select an ordinary Windows app.")
    pid = w.DWORD()
    user = ctypes.windll.user32
    user.GetWindowThreadProcessId(w.HWND(window.hwnd), ctypes.byref(pid))
    if (pid.value != window.pid or not user.IsWindowVisible(w.HWND(window.hwnd))
            or (not allow_minimized and user.IsIconic(w.HWND(window.hwnd)))):
        raise Unavailable("The window is no longer visible.")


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
        raise Unavailable("Windows could not read this app. Try another window.") from None


def visible(window, point):
    u = ctypes.windll.user32
    u.WindowFromPoint.restype = w.HWND
    u.WindowFromPoint.argtypes = [w.POINT]
    u.GetAncestor.restype = w.HWND
    child = u.WindowFromPoint(w.POINT(*point))
    return bool(child and u.GetAncestor(w.HWND(child), 2) == window.hwnd)


def visible_matches(query, hits):
    return [h for h in matches(query, hits) if visible(h.window, h.center)]


def locate(active, query, valid, *, scoped=False):
    """Prefer the current window, then look across the visible desktop."""
    from concurrent.futures import ThreadPoolExecutor
    from utils.desktop_windows import inventory
    if not active and not query.browser:
        raise Unavailable("Focus a window or name an application.")
    tabs = query.role == "tabitem"
    if active and (not query.browser or active.app in BROWSER_APPS.values()):
        hits = visible_matches(query, elements(active, tabs))
        if hits or scoped:
            return hits
    if scoped or not valid():
        return []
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
        return [hit for group in executor.map(inspect, candidates) for hit in group]


def bounds(window):
    protect(window)
    r = w.RECT()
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
        if not _near(prev, cursor(), 5) or not _free() or not valid():
            raise Unavailable("Pointer interrupted.")
        dx, dy = normalize_absolute(*pos, *screen)
        if _input((0xC001, dx, dy)) != 1:
            raise Unavailable("Pointer movement failed.")
        prev = pos
        if t == 1.:
            return
        time.sleep(.012)


def unchanged(hit):
    if hit.source == "Windows":
        return any(h == hit for h in elements(hit.window, hit.role == "tabitem"))
    from utils.screen_vision import same_pixels
    return same_pixels(hit)


def dispatch(hit, valid, arrived, gesture="click"):
    window = hit.window
    dest = hit.center
    protect(window)
    if not valid() or not visible(window, dest):
        raise Unavailable("The target is covered or has moved.")
    glide(dest, valid)
    if not valid() or not unchanged(hit):
        raise Unavailable("The target changed. Try again.")
    protect(window)
    if not (_free() and _near(cursor(), dest, 1) and visible(window, cursor()) and valid()):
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
    if gesture != "click":
        return gesture.capitalize() + " sent"
    if hit.role == "tabitem":
        time.sleep(.10)
        try:
            if any(h.identity == hit.identity and h.selected for h in elements(window, True)):
                return "Verified · Tab selected"
        except Unavailable:
            pass
        return "Clicked · Check the selected tab"
    return "Click sent"


def scroll(window, action, valid, arrived):
    from utils.windows_input import INPUT, MOUSEINPUT, _send_input
    left, top, right, bottom = bounds(window)
    dest = (left+right)//2, (top+bottom)//2
    if not visible(window, dest) or not valid():
        raise Unavailable("Window is covered.")
    glide(dest, valid)
    protect(window)
    if not (_free() and _near(cursor(), dest, 1) and visible(window, cursor()) and valid()):
        raise Unavailable("Scroll interrupted.")
    event = INPUT()
    event.type = 0
    event.union.mi = MOUSEINPUT(0, 0, 360 if action == "scroll up" else -360, 0x0800, 0, 0)
    arrived(dest)
    if not valid() or _send_input(1, ctypes.byref(event), ctypes.sizeof(INPUT)) != 1:
        raise Unavailable("Scroll interrupted.")
    return "Scroll sent"
