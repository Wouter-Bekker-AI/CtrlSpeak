"""Local Windows screen access and pointer input for a foreground-bound voice request."""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import ctypes
from ctypes import wintypes as w
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from utils.command_desktop import BROWSERS, _ordinary_process
from utils.command_intents import Unavailable
from utils.freefall.mapping import normalize_absolute
from utils.screen_privacy import protected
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
    if not window or not _default_input_desktop():
        raise Unavailable("Select an ordinary Windows app.")
    if not _ordinary_process(window.pid):
        raise Unavailable("Administrator (elevated) window is protected by Windows UIPI. Select an ordinary Windows app.")
    pid = w.DWORD()
    user = ctypes.windll.user32
    user.GetWindowThreadProcessId(w.HWND(window.hwnd), ctypes.byref(pid))
    if (pid.value != window.pid or not user.IsWindowVisible(w.HWND(window.hwnd))
            or (not allow_minimized and user.IsIconic(w.HWND(window.hwnd)))):
        raise Unavailable("The window is no longer visible.")
    from utils.desktop_windows import _title
    if protected(window.app, _title(window.hwnd)):
        raise ProtectedField("Select a window outside the protected application.")


class ProtectedField(Unavailable):
    """The reader declined this observation. Do not fall back to OCR or vision."""


class StaleTarget(Unavailable):
    """A target changed before any action was sent."""


class ReadFailed(Unavailable):
    """A failed accessibility query can still be resolved by local OCR."""


class _ReaderClient:
    """Persistent stdio worker for ScreenReader.exe serve (auto-restarts on EOF/timeout)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._exe = None

    def close(self):
        with self._lock:
            self._kill_locked()

    def _kill_locked(self):
        proc = self._proc
        self._proc = None
        self._exe = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                pass

    def _ensure_locked(self):
        exe = reader()
        if self._proc is not None and self._proc.poll() is None and self._exe == exe:
            return self._proc
        self._kill_locked()
        self._proc = subprocess.Popen(
            [str(exe), "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            cwd=exe.parent,
            bufsize=65536,
        )
        self._exe = exe
        return self._proc

    def call(self, payload: dict, *, timeout: float = 5.0, retry_eof: bool = True):
        raw_line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            for attempt in range(2 if retry_eof else 1):
                proc = self._ensure_locked()
                try:
                    proc.stdin.write(raw_line)
                    proc.stdin.flush()
                except (OSError, ValueError):
                    self._kill_locked()
                    if attempt == 0 and retry_eof:
                        continue
                    raise
                result = []
                done = threading.Event()

                def _read():
                    try:
                        result.append(proc.stdout.readline())
                    except (OSError, ValueError):
                        result.append(b"")
                    finally:
                        done.set()

                t = threading.Thread(target=_read, daemon=True)
                t.start()
                if not done.wait(timeout):
                    self._kill_locked()
                    raise subprocess.TimeoutExpired("ScreenReader.exe", timeout)
                line = result[0] if result else b""
                if not line:
                    self._kill_locked()
                    if attempt == 0 and retry_eof:
                        continue
                    raise EOFError("ScreenReader exited")
                return json.loads(line.decode("utf-8-sig"))
        raise EOFError("ScreenReader unavailable")


_READER_CLIENT = _ReaderClient()
atexit.register(_READER_CLIENT.close)
_GLIDE_TLS = threading.local()


def warm_reader() -> bool:
    """Pre-start the persistent ScreenReader.exe helper process if available (never raises)."""
    if sys.platform != "win32":
        return False
    try:
        if not reader().is_file():
            return False
        with _READER_CLIENT._lock:
            _READER_CLIENT._ensure_locked()
            return _READER_CLIENT._proc is not None and _READER_CLIENT._proc.poll() is None
    except Exception:
        return False


@contextmanager
def glide_speed(seconds: float):
    """Temporarily tune pointer glide duration on the calling thread."""
    previous = getattr(_GLIDE_TLS, "duration", None)
    _GLIDE_TLS.duration = float(seconds)
    try:
        yield
    finally:
        if previous is None:
            try:
                delattr(_GLIDE_TLS, "duration")
            except AttributeError:
                pass
        else:
            _GLIDE_TLS.duration = previous


def elements(window, tabs=False):
    protect(window)
    try:
        reply = _READER_CLIENT.call(
            {"op": "tabs" if tabs else "all", "hwnd": int(window.hwnd), "pid": int(window.pid)},
            timeout=5.0,
            retry_eof=True,
        )
        if reply.get("code") == 2:
            raise ProtectedField("Leave the protected field and try again.")
        if not reply.get("ok"):
            raise ValueError("reader failed")
        return from_rows(window, reply.get("data") or [])
    except Unavailable:
        raise
    except (ValueError, OSError, KeyError, TypeError, EOFError, subprocess.SubprocessError):
        raise ReadFailed("Windows could not read this app. Try another window.") from None


def focused_element(window):
    """Query the currently focused UIA node via the persistent ScreenReader worker."""
    protect(window)
    try:
        reply = _READER_CLIENT.call(
            {"op": "focus", "hwnd": int(window.hwnd), "pid": int(window.pid)},
            timeout=4.0,
            retry_eof=True,
        )
        if reply.get("code") == 2:
            raise ProtectedField("Leave the protected field and try again.")
        if not reply.get("ok"):
            raise ValueError("focus failed")
        data = reply["data"]
        return data["id"], data["role"]
    except Unavailable:
        raise
    except (ValueError, OSError, KeyError, TypeError, EOFError, subprocess.SubprocessError):
        raise Unavailable("Cannot verify the focused field.") from None


def probe_point(window, point):
    """Fast FromPoint UIA lookup for unchanged/_outcome checks (~10 ms)."""
    if sys.platform != "win32" or not (hasattr(window, "hwnd") and hasattr(window, "pid")):
        return None
    protect(window)
    try:
        reply = _READER_CLIENT.call(
            {"op": "probe", "hwnd": int(window.hwnd), "pid": int(window.pid),
             "x": int(point[0]), "y": int(point[1])},
            timeout=2.0,
            retry_eof=True,
        )
        if reply.get("code") == 2:
            raise ProtectedField("Leave the protected field and try again.")
        if reply.get("ok"):
            return reply.get("data") or []
    except (ValueError, OSError, KeyError, TypeError, EOFError, subprocess.SubprocessError):
        pass
    return None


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


def redaction_bounds(window):
    """Read only the outer rectangle, including shadows, even for an elevated vault.

    Do not use this for targeting. Input and UIA always require protect().
    """
    if sys.platform != "win32":
        return bounds(window)
    from utils.desktop_windows import _rect
    pid = w.DWORD()
    user = ctypes.windll.user32
    if (not user.GetWindowThreadProcessId(w.HWND(window.hwnd), ctypes.byref(pid))
            or pid.value != window.pid or not user.IsWindowVisible(w.HWND(window.hwnd))):
        raise Unavailable("A protected window changed.")
    return _rect(window.hwnd)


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


def _wait_free(valid, timeout=.25):
    """Allow a freshly lifted hotkey (e.g. Ctrl+Space or Enter) up to 250 ms to release."""
    if _free():
        return True
    until = time.monotonic() + max(0.0, float(timeout))
    while valid():
        if _free():
            return True
        if time.monotonic() >= until:
            return False
        time.sleep(.01)
    return False


def _near(a, b, margin):
    return max(abs(a[0]-b[0]), abs(a[1]-b[1])) <= margin


def _wait_for_motion(origin, expected, valid):
    """Windows can deliver SendInput after the next timer tick on busy desktops."""
    until = time.monotonic() + .09
    while True:
        actual = cursor()
        if _near(expected, actual, 2):
            return
        if not _near(origin, actual, 3):
            raise Unavailable("Pointer moved during the request.")
        if not valid() or time.monotonic() >= until:
            raise Unavailable("Windows did not finish moving the pointer.")
        time.sleep(.004)


def glide(end, valid):
    """Move the real pointer. The click-through companion follows on Qt's UI thread."""
    if not _wait_free(valid):
        raise Unavailable("Release the mouse buttons and modifier keys.")
    start = cursor()
    screen = virtual_screen()
    prev = start
    duration = max(.04, float(getattr(_GLIDE_TLS, "duration", .24)))
    started = time.monotonic()
    while True:
        t = min(1., (time.monotonic() - started)/duration)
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


def _probe_matches(hit, rows):
    raw_name = hit.name if hit.raw_name is None else hit.raw_name
    for row in rows:
        if (row.get("id") == hit.identity and row.get("role") == hit.role
                and row.get("name") == raw_name
                and tuple(row.get("rect") or ()) == hit.rect
                and row.get("state") == hit.state
                and row.get("method") == hit.method
                and row.get("automation") == hit.automation):
            return True
    return False


def unchanged(hit):
    if hit.source == "Windows":
        if hasattr(hit.window, "hwnd") and hasattr(hit.window, "pid"):
            probed = probe_point(hit.window, hit.center)
            if probed is not None and _probe_matches(hit, probed):
                return True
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
                   method=hit.method, parent=hit.raw_parent or hit.parent, rect=list(hit.rect),
                   automation=hit.automation, owner=hit.owner)
    try:
        # Never retry activate on EOF/timeout: an uncertain invocation must not double-fire.
        reply = _READER_CLIENT.call(
            {"op": "activate", "hwnd": int(hit.window.hwnd), "pid": int(hit.window.pid), "request": payload},
            timeout=5.0,
            retry_eof=False,
        )
        if not reply.get("ok"):
            raise Unavailable("Windows declined activation. Check the current control.")
    except Unavailable:
        raise
    except (subprocess.SubprocessError, OSError, EOFError, ValueError, KeyError, TypeError):
        # Do not fall back to pointer input after an uncertain invocation.
        raise Unavailable("Activation unconfirmed. Check the app before trying again.") from None


def _outcome(hit, native):
    if hit.state is not None or hit.role == "tabitem":
        raw_name = hit.name if hit.raw_name is None else hit.raw_name
        for delay in (.06, .14):
            time.sleep(delay)
            observed_role = observed_selected = observed_state = None
            probed = probe_point(hit.window, hit.center) if hasattr(hit.window, "hwnd") else None
            if probed is not None:
                match = next((r for r in probed if r.get("id") == hit.identity and r.get("role") == hit.role
                              and (hit.role == "tabitem" or r.get("name") == raw_name)), None)
                if match is not None:
                    observed_role = match["role"]
                    observed_selected = bool(match.get("selected"))
                    observed_state = match.get("state")
            if observed_role is None:
                try:
                    rows = elements(hit.window, hit.role == "tabitem")
                except Unavailable:
                    break
                observed = next((h for h in rows if h.identity == hit.identity and h.role == hit.role
                                 and (hit.role == "tabitem" or (h.parent, h.name) == (hit.parent, hit.name))), None)
                if not observed:
                    break
                observed_role = observed.role
                observed_selected = observed.selected
                observed_state = observed.state
            if observed_role == "tabitem" and observed_selected:
                return "Verified · Tab selected"
            if observed_role in ("radiobutton", "listitem") and observed_state is True:
                return "Verified · Selected"
            if observed_state is not None and observed_state != hit.state:
                if observed_role in ("treeitem", "menuitem"):
                    return "Verified · Expanded" if observed_state else "Verified · Collapsed"
                return "Verified · On" if observed_state else "Verified · Off"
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
    if not (_wait_free(valid) and _near(cursor(), dest, 2) and visible(window, cursor()) and valid()):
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
            raise Unavailable("Cannot click an elevated Administrator window (protected by Windows UIPI).")
    if not valid():
        raise Unavailable("Cancelled.")
    glide(dest, valid)
    if not (_wait_free(valid) and _near(cursor(), dest, 2) and point_on_monitor(*cursor()) and valid()):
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


def move_point(point, valid):
    """Move and park the pointer at a desktop coordinate to reveal hover UI."""
    dest = (int(point[0]), int(point[1]))
    if not point_on_monitor(*dest):
        raise Unavailable("Point is outside every connected monitor.")
    if sys.platform == "win32":
        if not _default_input_desktop():
            raise Unavailable("Protected desktop. No action taken.")
        owner = window_at(dest)
        if owner and not _ordinary_process(owner[1]):
            raise Unavailable("Cannot hover over an elevated Administrator window (protected by Windows UIPI).")
    if not valid():
        raise Unavailable("Cancelled.")
    # If already within 2 px of dest, nudge 3 px first so HTML5/Chrome fires WM_MOUSEMOVE
    # and wakes auto-hidden video control bars or hover menus.
    if _near(cursor(), dest, 2):
        nudge = (dest[0] - 3, dest[1]) if point_on_monitor(dest[0] - 3, dest[1]) else (dest[0] + 3, dest[1])
        if point_on_monitor(*nudge):
            glide(nudge, valid)
    glide(dest, valid)
    if not (_wait_free(valid) and _near(cursor(), dest, 2) and point_on_monitor(*cursor()) and valid()):
        raise Unavailable("Pointer or target changed.")
    return "Pointer moved"


def scroll(window, action, valid, arrived, *, point=None, ticks=3, verify=True):
    from utils.windows_input import INPUT, MOUSEINPUT, _send_input
    left, top, right, bottom = bounds(window)
    dest = point or ((left+right)//2, (top+bottom)//2)
    if not 1 <= ticks <= 36 or not visible(window, dest) or not valid():
        raise Unavailable("Window is covered.")
    glide(dest, valid)
    if sys.platform == "win32":
        # Allow Chrome/Chromium hover tracking to settle so wheel ticks aren't double-counted.
        time.sleep(.06)
    protect(window)
    if not (_wait_free(valid) and _near(cursor(), dest, 2) and visible(window, cursor()) and valid()):
        raise Unavailable("Scroll interrupted.")
    from utils.screen_vision import capture
    from utils.opensky.outcome import scroll_moved
    box = (max(left, dest[0]-420), max(top, dest[1]-420),
           min(right, dest[0]+420), min(bottom, dest[1]+420))
    vertical = action in ("scroll up", "scroll down")
    before = None
    if verify and vertical:
        try:
            before = capture(box)
        except OSError:
            before = None
    sign = (120 if action == "scroll up" else -120) if vertical else (120 if action == "scroll right" else -120)
    flag = 0x0800 if vertical else 0x01000
    arrived(dest)
    remaining = int(ticks)
    while remaining > 0:
        if not valid():
            raise Unavailable("Scroll interrupted.")
        step = min(remaining, 8)
        event = INPUT()
        event.type = 0
        event.union.mi = MOUSEINPUT(0, 0, step * sign, flag, 0, 0)
        if _send_input(1, ctypes.byref(event), ctypes.sizeof(INPUT)) != 1:
            raise Unavailable("Scroll interrupted.")
        remaining -= step
        if remaining > 0:
            time.sleep(.025)
    if before is not None:
        time.sleep(.24)
        try:
            if valid() and scroll_moved(before, capture(box), action == "scroll down"):
                return "Verified · Scrolled"
        except OSError:
            pass
    return "Scroll sent"
