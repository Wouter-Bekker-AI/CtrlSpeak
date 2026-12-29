"""Find and arrange ordinary application windows in physical desktop coordinates."""
from __future__ import annotations

import ctypes
from ctypes import wintypes as w
from dataclasses import dataclass
import re
import sys
import time

from utils import screen_windows as win
from utils.command_desktop import Target
from utils.command_intents import Unavailable
from utils.screen_targets import tokens
from utils.screen_privacy import protected


@dataclass(frozen=True)
class Display:
    number: int
    work: tuple[int, int, int, int]  # left, top, right, bottom (excluding taskbars)
    primary: bool = False

    @property
    def center(self):
        l, t, r, b = self.work
        return (l+r)//2, (t+b)//2


@dataclass(frozen=True)
class Window:
    target: Target
    title: str
    display: Display
    minimized: bool

    @property
    def caption(self):
        return f"Screen {self.display.number} · {self.target.app} · {self.title[:58]}"


def select_display(displays, where, current=None):
    if not where and current:
        return current
    choices = []
    if where.isdigit():
        choices = [d for d in displays if d.number == int(where)]
    elif where in ("primary", "secondary"):
        choices = [d for d in displays if d.primary == (where == "primary")]
    elif where in ("other", "next", "previous") and current in displays and len(displays) > 1:
        if where == "other":
            choices = [d for d in displays if d != current]
        else:
            delta = 1 if where == "next" else -1
            choices = [displays[(displays.index(current)+delta) % len(displays)]]
    elif where in ("left", "right", "top", "bottom", "center") and len(displays) > 1:
        axis = int(where in ("top", "bottom"))
        values = sorted(d.center[axis] for d in displays)
        if where != "center" or len(values) % 2:
            value = values[{"left": 0, "top": 0, "right": -1, "bottom": -1,
                            "center": len(values)//2}[where]]
            choices = [d for d in displays if d.center[axis] == value]
    if len(choices) != 1:
        raise Unavailable("Name a connected display by number.")
    return choices[0]


def placement(rect, source, dest, edge):
    l, t, r, b = dest.work
    if edge in ("left", "right"):
        mid = (l+r)//2
        return (l, t, mid, b) if edge == "left" else (mid, t, r, b)
    if edge in ("top", "bottom"):
        mid = (t+b)//2
        return (l, t, r, mid) if edge == "top" else (l, mid, r, b)
    # Preserve the user's relative placement without crossing a taskbar.
    def axis(start, end, old, limit, low, high):
        size = min(end-start, high-low)
        fraction = .5 if edge == "center" or limit-old <= size else (start-old)/(limit-old-size)
        pos = low + round(max(0., min(fraction, 1.)) * (high-low-size))
        return pos, pos+size
    x, right = axis(rect[0], rect[2], source.work[0], source.work[2], l, r)
    y, bottom = axis(rect[1], rect[3], source.work[1], source.work[3], t, b)
    return x, y, right, bottom


def relative_bounds(rect, work, size):
    l, t, r, b = rect
    x, y, right, bottom = work
    factor = .88 if size in ("smaller", "narrower") else 1.12
    width = min(right-x, max(1, round((r-l)*factor)))
    height = min(bottom-y, max(1, round((b-t)*(1 if size in ("wider", "narrower") else factor))))
    left = max(x, min((l+r-width)//2, right-width))
    top = max(y, min((t+b-height)//2, bottom-height))
    return left, top, left+width, top+height


def _key(value):
    # Control keys and common application abbreviations are spoken in full.
    aliases = {"control": "ctrl", "microsoft": "ms"}
    return "".join(aliases.get(w, w) for w in tokens(value))


def _score(window, name):
    key = _key(name)
    if not key:
        return 1
    if key == "browser":
        return int(window.target.app in win.BROWSER_APPS.values())
    for value in (window.target.app, window.title):
        if key == _key(value):
            return 3
    words = [_key(word) for word in tokens(window.title)]
    for i in range(len(words)):
        chunk = ""
        for token in words[i:]:
            chunk += token
            if chunk == key:
                return 2
            if len(chunk) >= len(key):
                break
    return 0


def resolve(scope, active, windows, displays, previous=None):
    active_window = next((w for w in windows if active and w.target.hwnd == active.hwnd
                          and w.target.pid == active.pid), None)
    if scope.screen:
        screen = select_display(displays, scope.screen, active_window.display if active_window else None)
        windows = [w for w in windows if w.display == screen]
    if scope.name in ("this", "it") or not (scope.name or scope.screen):
        ref = previous if scope.name == "it" and previous else active
        return [w for w in windows if ref and (w.target.hwnd, w.target.pid) == (ref.hwnd, ref.pid)]
    scored = [(score, w) for w in windows if (score := _score(w, scope.name))]
    best = max((score for score, _ in scored), default=0)
    return [w for score, w in scored if score == best]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [("size", w.DWORD), ("area", w.RECT), ("work", w.RECT),
                ("flags", w.DWORD), ("device", w.WCHAR * 32)]


def _coords(rect):
    return rect.left, rect.top, rect.right, rect.bottom


def monitors():
    u = ctypes.windll.user32
    result = {}

    @ctypes.WINFUNCTYPE(w.BOOL, w.HANDLE, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)
    def collect(handle, dc, rect, param):
        info = _MonitorInfo()
        info.size = ctypes.sizeof(info)
        if not u.GetMonitorInfoW(w.HANDLE(handle), ctypes.byref(info)):
            return False
        suffix = re.search(r"(\d+)$", info.device)
        number = int(suffix[1]) if suffix else len(result)+1
        result[handle] = Display(number, _coords(info.work), bool(info.flags & 1))
        return True

    if not u.EnumDisplayMonitors(None, None, collect, 0) or not result:
        raise Unavailable("Windows could not identify your displays.")
    return result


def _monitor(hwnd):
    fn = ctypes.windll.user32.MonitorFromWindow
    fn.restype = w.HANDLE
    return fn(w.HWND(hwnd), 2)


def _title(hwnd):
    text = ctypes.create_unicode_buffer(512)
    ctypes.windll.user32.GetWindowTextW(w.HWND(hwnd), text, len(text))
    return " ".join(text.value.split())


def _cloaked(hwnd):
    flag = w.DWORD()
    return (ctypes.windll.dwmapi.DwmGetWindowAttribute(w.HWND(hwnd), 14, ctypes.byref(flag),
            ctypes.sizeof(flag)) == 0 and bool(flag.value))


def inventory_with_elevated(active):
    """Return (ordinary_windows, elevated_windows, displays).

    Elevated/Administrator windows are exposed read-only for UIPI awareness;
    execution paths remain strictly fail-closed via ``_ordinary_process``.
    """
    from utils.windows_input import get_window_process_name, get_class_name
    if sys.platform != "win32":
        return [], [], []
    screens = monitors()
    ordinary = []
    elevated = []
    u = ctypes.windll.user32

    @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def collect(hwnd, _):
        handle = w.HWND(hwnd)
        if (not u.IsWindowVisible(handle) or
                get_class_name(hwnd) in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd")):
            return True
        title = _title(hwnd)
        # Include even a small floating or untitled vault for redaction.
        # It is omitted from planner metadata and cannot receive agent input.
        if (not title or u.GetWindowLongW(handle, -20) & 0x80) and not protected(
                get_window_process_name(hwnd), title):
            return True
        pid = w.DWORD()
        if not u.GetWindowThreadProcessId(handle, ctypes.byref(pid)) or _cloaked(hwnd):
            return True
        screen = screens.get(_monitor(hwnd))
        if not screen:
            return True
        is_ordinary = win._ordinary_process(pid.value)
        if active and hwnd == active.hwnd and pid.value == active.pid and is_ordinary:
            target = active
        else:
            exe = get_window_process_name(hwnd)
            if exe == "applicationframehost.exe":
                low = title.casefold()
                app = "Calculator" if "calculator" in low else "Settings" if "settings" in low else title
            else:
                app = win.BROWSER_APPS.get(exe) or {"winword.exe": "Word", "explorer.exe": "File Explorer",
                      "powerpnt.exe": "PowerPoint", "excel.exe": "Excel", "notepad.exe": "Notepad",
                      "calculatorapp.exe": "Calculator", "code.exe": "Visual Studio Code"}.get(
                          exe, exe.removesuffix(".exe"))
            target = Target(hwnd, pid.value, 0, app or "Application")
        row = Window(target, title, screen, bool(u.IsIconic(handle)))
        if is_ordinary:
            ordinary.append(row)
        else:
            elevated.append(row)
        return True

    if not u.EnumWindows(collect, 0):
        raise Unavailable("Windows could not list your applications.")
    return ordinary, elevated, sorted(screens.values(), key=lambda d: d.number)


def inventory(active):
    ordinary, _elevated, displays = inventory_with_elevated(active)
    return ordinary, displays


def find(scope, active, previous):
    windows, displays = inventory(active)
    rows = resolve(scope, active, windows, displays, previous)
    if not rows:
        raise Unavailable("No matching window. Try part of the title or the app name.")
    return rows


def _rect(hwnd):
    rect = w.RECT()
    if not ctypes.windll.user32.GetWindowRect(w.HWND(hwnd), ctypes.byref(rect)):
        raise Unavailable("Window bounds unavailable.")
    return _coords(rect)


def _wait(check, valid, timeout=1.5):
    end = time.monotonic() + timeout
    while valid():
        if check():
            return
        if time.monotonic() > end:
            raise Unavailable("Windows did not confirm the change. Check the window.")
        time.sleep(.025)
    raise Unavailable("Window change interrupted.")


def validate(row):
    target = row.target
    win.protect(target, allow_minimized=True)
    screens = monitors()
    if (_title(target.hwnd) != row.title or _cloaked(target.hwnd)
            or screens.get(_monitor(target.hwnd)) != row.display):
        raise Unavailable("Window or display changed. Try again.")
    return sorted(screens.values(), key=lambda d: d.number)


def _force_foreground(u, hwnd):
    """Fallback when Windows' foreground lock prevents bare SetForegroundWindow."""
    try:
        kernel = ctypes.windll.kernel32
        cur_tid = kernel.GetCurrentThreadId()
        fg = u.GetForegroundWindow()
        fg_tid = u.GetWindowThreadProcessId(w.HWND(fg), None) if fg else 0
        target_tid = u.GetWindowThreadProcessId(hwnd, None)
        attached_fg = bool(fg_tid and fg_tid != cur_tid and u.AttachThreadInput(cur_tid, fg_tid, True))
        attached_target = bool(target_tid and target_tid not in (cur_tid, fg_tid)
                               and u.AttachThreadInput(cur_tid, target_tid, True))
        try:
            u.BringWindowToTop(hwnd)
            u.SetForegroundWindow(hwnd)
        finally:
            if attached_target:
                u.AttachThreadInput(cur_tid, target_tid, False)
            if attached_fg:
                u.AttachThreadInput(cur_tid, fg_tid, False)
    except (AttributeError, OSError):
        pass


def operate(row, task, valid, begin, foreground):
    """Recheck identity before any focus change and observe the requested result."""
    screens = validate(row)
    dest = select_display(screens, task.destination, row.display)
    u = ctypes.windll.user32
    hwnd = w.HWND(row.target.hwnd)
    minimized = lambda: bool(u.IsIconic(hwnd))
    maximized = lambda: bool(u.IsZoomed(hwnd))
    def focused():
        current = foreground()
        return current and (current.hwnd, current.pid) == (row.target.hwnd, row.target.pid)

    def check():
        if not valid():
            raise Unavailable("Window change interrupted.")
        win.protect(row.target, allow_minimized=True)

    def show(code, observed):
        check()
        u.ShowWindowAsync(hwnd, code)
        _wait(observed, valid)

    if not valid() or not begin():
        raise Unavailable("Window change interrupted.")
    if task.action == "minimize":
        if not minimized():
            show(6 if focused() else 7, minimized)
        return "Verified · Minimized"
    if task.action == "maximize":
        if not maximized():
            show(3, maximized)
        return "Verified · Maximized"
    if task.action == "focus":
        if minimized():
            show(9, lambda: not minimized())
        if not focused():
            check()
            if not u.SetForegroundWindow(hwnd):
                _force_foreground(u, hwnd)
            _wait(focused, valid)
        return "Verified · Window focused"
    if task.action not in ("move", "restore", "resize"):
        raise Unavailable("Unknown window operation.")
    if minimized():
        show(9, lambda: not minimized())
    was_maximized = maximized()
    if was_maximized:
        show(9, lambda: not maximized() and not minimized())
    if task.action == "restore":
        return "Verified · Restored"
    check()
    if task.action == "resize":
        x, y, r, b = relative_bounds(_rect(row.target.hwnd), dest.work, task.placement)
    else:
        x, y, r, b = placement(_rect(row.target.hwnd), row.display, dest, task.placement)
    # SWP_NOACTIVATE | SWP_NOZORDER | SWP_ASYNCWINDOWPOS
    if not u.SetWindowPos(hwnd, None, x, y, r-x, b-y, 0x4014):
        raise Unavailable("Windows declined the move.")
    def arrived():
        rect = _rect(row.target.hwnd)
        return (max(abs(a-b) for a, b in zip(rect, (x, y, r, b))) <= 12 and
                monitors().get(_monitor(row.target.hwnd)) == dest)
    if dest != row.display:
        # Moving between scaling factors can cause WM_DPICHANGED to supply a
        # new size. Reapply the requested bounds once on the destination.
        _wait(lambda: monitors().get(_monitor(row.target.hwnd)) == dest, valid)
        time.sleep(.08)
        if not arrived():
            check()
            if not u.SetWindowPos(hwnd, None, x, y, r-x, b-y, 0x4014):
                raise Unavailable("Windows declined the new size.")
    _wait(arrived, valid)
    if was_maximized and not task.placement:
        show(3, maximized)
    if task.action == "resize":
        return "Verified · Resized"
    return f"Verified · Moved to screen {dest.number}"
