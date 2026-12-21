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


def protect(window):
    from utils.dictation_integration import desktop_target
    if not window or not desktop_target() or not _ordinary_process(window.pid):
        raise Unavailable("Select an ordinary Windows app.")
    pid = w.DWORD()
    user = ctypes.windll.user32
    user.GetWindowThreadProcessId(w.HWND(window.hwnd), ctypes.byref(pid))
    if pid.value != window.pid or user.IsIconic(w.HWND(window.hwnd)) or not user.IsWindowVisible(w.HWND(window.hwnd)):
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


def browsers(active):
    from utils.windows_input import get_window_process_name
    user = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def visit(hwnd, _):
        if (hwnd != active.hwnd and user.IsWindowVisible(w.HWND(hwnd)) and
                not user.IsIconic(w.HWND(hwnd)) and user.GetWindowTextLengthW(w.HWND(hwnd))):
            app = BROWSER_APPS.get(get_window_process_name(hwnd))
            if app:
                pid = w.DWORD()
                user.GetWindowThreadProcessId(w.HWND(hwnd), ctypes.byref(pid))
                if _ordinary_process(pid.value):
                    found.append(Target(hwnd, pid.value, 0, app))
        return True

    user.EnumWindows(visit, 0)
    return found


def visible(window, point):
    u = ctypes.windll.user32
    u.WindowFromPoint.restype = w.HWND
    u.WindowFromPoint.argtypes = [w.POINT]
    u.GetAncestor.restype = w.HWND
    child = u.WindowFromPoint(w.POINT(*point))
    return bool(child and u.GetAncestor(w.HWND(child), 2) == window.hwnd)


def visible_matches(query, hits):
    return [h for h in matches(query, hits) if visible(h.window, h.center)]


def locate(active, query, valid):
    """Prefer the app under voice control. Search other visible browsers for named tabs."""
    if not active:
        raise Unavailable("Focus the screen you want to control.")
    tabs = query.role == "tabitem"
    if not query.browser or active.app in BROWSER_APPS.values():
        result = visible_matches(query, elements(active, tabs))
        if result or not (tabs or query.browser):
            return result
    found = []
    for other in browsers(active):
        if not valid():
            raise Unavailable("Selection cancelled.")
        try:
            found.extend(visible_matches(query, elements(other, tabs)))
        except Unavailable:
            continue
    return found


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


def dispatch(hit, valid, arrived):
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
    sent = _input((2, 0, 0), (4, 0, 0))
    if sent != 2:
        if sent == 1:
            _input((4, 0, 0))
        raise Unavailable("Click incomplete. Check the screen.")
    if hit.role == "tabitem":
        time.sleep(.10)
        try:
            if any(h.identity == hit.identity and h.selected for h in elements(window, True)):
                return "Verified · Tab selected"
        except Unavailable:
            pass
        return "Clicked · Check the selected tab"
    return "Click sent"
