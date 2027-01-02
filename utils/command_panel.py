"""Qt-owned, non-activating review panel, floating Agent Bar, and transparent highlight."""
from __future__ import annotations

import ctypes
import math
import os
import sys

from PySide6.QtCore import QMetaObject, QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetricsF, QGuiApplication
from PySide6.QtQuick import QQuickView

from utils import annotations as marks_layout
from utils.config_paths import get_app_base_dir

WORKING_PHASES = frozenset({"listening", "recognizing", "checking", "aiming", "running", "review", "verify", "choose"})
HIDE_DOCK_PHASES = frozenset({"aiming"})
WDA_EXCLUDEFROMCAPTURE = 0x11
_IGNORED_FOREGROUND_CLASSES = frozenset({
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Progman",
    "WorkerW",
    "NotifyIconOverflowWindow",
})
_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000
_DWMWA_CLOAKED = 14


def _position_review_panel(area, w, h, target_rect, dock_rect):
    """Place the review/choice card inside `area` without overlapping `dock_rect` or `target_rect`."""
    margin = 18
    gap = 14
    max_x = max(area.left(), area.right() - w + 1)
    max_y = max(area.top(), area.bottom() - h + 1)

    def _clamp(cx, cy):
        return (
            max(area.left(), min(max_x, int(cx))),
            max(area.top(), min(max_y, int(cy))),
        )

    right_x = area.right() - w - margin
    left_x = area.left() + margin
    bottom_y = area.bottom() - h - margin
    top_y = area.top() + margin

    candidates = [_clamp(right_x, bottom_y)]
    if dock_rect is not None and dock_rect.isValid():
        if dock_rect.top() - h - gap >= area.top() + 8:
            candidates.append(_clamp(right_x, dock_rect.top() - h - gap))
            candidates.append(_clamp(left_x, dock_rect.top() - h - gap))
        if dock_rect.bottom() + gap + h <= area.bottom() - 8:
            candidates.append(_clamp(right_x, dock_rect.bottom() + gap))
    candidates.extend([
        _clamp(right_x, top_y),
        _clamp(left_x, top_y),
        _clamp(left_x, bottom_y),
    ])

    has_dock = dock_rect is not None and dock_rect.isValid()
    has_target = target_rect is not None and target_rect.isValid()
    best = candidates[0]
    best_score = (2, 2)
    for cx, cy in candidates:
        cand = QRect(cx, cy, w, h)
        hits_dock = 1 if (has_dock and cand.adjusted(-6, -6, 6, 6).intersects(dock_rect)) else 0
        hits_target = 1 if (has_target and cand.intersects(target_rect)) else 0
        score = (hits_dock, hits_target)
        if score == (0, 0):
            return cx, cy
        if score < best_score:
            best_score = score
            best = (cx, cy)
    return best


def _ensure_click_through(window):
    """Enforce Win32 WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE after show()."""
    if sys.platform != "win32":
        return False
    try:
        if QGuiApplication.platformName() == "offscreen":
            return False
        hwnd = int(window.winId() or 0)
        if not hwnd:
            return False
        user32 = ctypes.windll.user32
        handle = _win32_handle(hwnd)
        exstyle = int(user32.GetWindowLongW(handle, _GWL_EXSTYLE) or 0)
        desired = exstyle | _WS_EX_TRANSPARENT | _WS_EX_LAYERED | _WS_EX_NOACTIVATE
        if desired != exstyle:
            user32.SetWindowLongW(handle, _GWL_EXSTYLE, desired)
        return True
    except Exception:
        return False


def _exclude_annotations_from_capture(window):
    """Apply WDA_EXCLUDEFROMCAPTURE unless explicit visual-test env flag disables it."""
    if os.environ.get("CTRLSPEAK_TEST_CAPTURE_ANNOTATIONS") == "1":
        return False
    return _exclude_from_capture(window)


def _win32_physical_monitors():
    """Return [(device_name, left, top, width, height)] in physical virtual-desktop pixels."""
    if sys.platform != "win32" or not hasattr(ctypes, "WINFUNCTYPE"):
        return []
    try:
        if QGuiApplication.platformName() == "offscreen":
            return []
        from ctypes import wintypes as w

        class _MonitorInfoEx(ctypes.Structure):
            _fields_ = [
                ("cbSize", w.DWORD),
                ("rcMonitor", w.RECT),
                ("rcWork", w.RECT),
                ("dwFlags", w.DWORD),
                ("szDevice", w.WCHAR * 32),
            ]

        user32 = ctypes.windll.user32
        monitors = []

        @ctypes.WINFUNCTYPE(w.BOOL, w.HANDLE, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)
        def collect(hmon, _hdc, _rect, _param):
            info = _MonitorInfoEx()
            info.cbSize = ctypes.sizeof(info)
            if user32.GetMonitorInfoW(w.HANDLE(hmon), ctypes.byref(info)):
                r = info.rcMonitor
                monitors.append((
                    str(info.szDevice or ""),
                    int(r.left), int(r.top),
                    max(1, int(r.right - r.left)), max(1, int(r.bottom - r.top)),
                ))
            return True

        user32.EnumDisplayMonitors(None, None, collect, 0)
        return monitors
    except Exception:
        return []


def _resolve_screen_physical_rects(screens, physical_monitors=None):
    """Map each QScreen to its physical virtual-desktop rect (left, top, width, height)."""
    monitors = list(_win32_physical_monitors()) if physical_monitors is None else list(physical_monitors)
    by_name = {name.lower(): idx for idx, (name, *_) in enumerate(monitors) if name}
    used = set()
    mapping = {}
    for screen in screens:
        geom = screen.geometry()
        dpr = float(screen.devicePixelRatio() or 1.0)
        name = str(screen.name() or "").lower()
        matched = by_name.get(name)
        if matched is not None and matched not in used:
            used.add(matched)
            mapping[screen] = tuple(monitors[matched][1:])
            continue
        # Fallback match by closest top-left origin among unused physical monitors.
        best_idx = None
        best_dist = None
        for idx, (_mname, ml, mt, mw, mh) in enumerate(monitors):
            if idx in used:
                continue
            dist = abs(ml - geom.x()) + abs(mt - geom.y())
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx is not None and best_dist is not None and best_dist <= 8:
            used.add(best_idx)
            _, ml, mt, mw, mh = monitors[best_idx]
            mapping[screen] = (ml, mt, mw, mh)
            continue
        mapping[screen] = (
            int(geom.x()),
            int(geom.y()),
            max(1, round(geom.width() * dpr)),
            max(1, round(geom.height() * dpr)),
        )
    return mapping


def _mark_anchor_point(mark):
    """Select the primary physical anchor point (x, y) used to route a mark to a monitor."""
    target = mark.get("targetRect") or mark.get("rect")
    if isinstance(target, (list, tuple)) and len(target) == 4:
        return float(target[0]) + float(target[2]) * .5, float(target[1]) + float(target[3]) * .5
    end = mark.get("end")
    if isinstance(end, (list, tuple)) and len(end) == 2:
        return float(end[0]), float(end[1])
    start = mark.get("start")
    if isinstance(start, (list, tuple)) and len(start) == 2:
        return float(start[0]), float(start[1])
    lr = mark.get("labelRect")
    if isinstance(lr, (list, tuple)) and len(lr) == 4:
        return float(lr[0]) + float(lr[2]) * 0.5, float(lr[1]) + float(lr[3]) * 0.5
    return None


def project_annotations_to_screens(annotations, screens, *, physical_monitors=None):
    """Route physical-pixel annotations to each QScreen and convert into screen-local logical coords."""
    if not annotations or not screens:
        return {}
    phys_by_screen = _resolve_screen_physical_rects(screens, physical_monitors=physical_monitors)
    grouped = {}
    for raw in annotations:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or "")
        if kind not in ("box", "arrow", "callout", "circle", "step"):
            continue
        anchor = _mark_anchor_point(raw)
        target_screen = None
        if anchor is not None:
            ax, ay = anchor
            for screen in screens:
                pl, pt, pw, ph = phys_by_screen[screen]
                if pl <= ax < pl + pw and pt <= ay < pt + ph:
                    target_screen = screen
                    break
        if target_screen is None:
            # Never transplant an old highlight to an unrelated display
            # after a monitor is removed or the virtual layout changes.
            continue

        pl, pt, pw, ph = phys_by_screen[target_screen]
        geom = target_screen.geometry()
        lw = max(1.0, float(geom.width()))
        lh = max(1.0, float(geom.height()))
        sx = lw / max(1.0, float(pw))
        sy = lh / max(1.0, float(ph))

        def _pt(pair):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                return [round((float(pair[0]) - pl) * sx, 1), round((float(pair[1]) - pt) * sy, 1)]
            return None

        def _rect(box):
            if isinstance(box, (list, tuple)) and len(box) == 4:
                return [
                    round((float(box[0]) - pl) * sx, 1),
                    round((float(box[1]) - pt) * sy, 1),
                    max(1.0, round(float(box[2]) * sx, 1)),
                    max(1.0, round(float(box[3]) * sy, 1)),
                ]
            return None

        has_vec = isinstance(raw.get("start"), (list, tuple)) and isinstance(raw.get("end"), (list, tuple))
        projected = {
            "id": str(raw.get("id") or ""),
            "kind": kind,
            "rect": _rect(raw.get("rect")),
            "targetRect": _rect(raw.get("targetRect")),
            "start": _pt(raw.get("start")),
            "end": _pt(raw.get("end")),
            "labelRect": _rect(raw.get("labelRect")),
            "text": str(raw.get("text") or ""),
            "color": str(raw.get("color") or "aurora"),
            "placement": str(raw.get("placement") or "auto"),
            "arrow": bool(raw.get("arrow", kind in ("arrow", "callout") or (kind == "step" and has_vec))),
            "curved": bool(raw.get("curved", False)),
            "stepNumber": int(raw.get("stepNumber") or 0),
            "spotlight": bool(raw.get("spotlight", False)),
            "pin": bool(raw.get("pin", False)),
        }
        grouped.setdefault(target_screen, []).append(projected)
    return grouped


def layout_annotation_labels(group, width, height):
    """Reflow after DPI projection. QML draws these same measured logical rectangles."""
    font = QFont("Segoe UI" if sys.platform == "win32" else "DejaVu Sans")
    font.setPixelSize(13)
    font.setWeight(QFont.Weight.DemiBold)
    metrics = QFontMetricsF(font)
    screen = (0, 0, int(width), int(height))
    blocked = [m.get("targetRect") or m.get("rect") for m in group]
    blocked = [box for box in blocked if box]
    output = []
    for original in group:
        mark = dict(original)
        output.append(mark)
        label = mark.get("labelRect")
        text = mark.get("text")
        if not label or not text:
            continue
        w = min(300, max(40, width - 24), max(88, math.ceil(metrics.horizontalAdvance(text)) + 34))
        wrap = int(Qt.TextFlag.TextWordWrap) | int(Qt.TextFlag.TextWrapAnywhere)
        area = metrics.boundingRect(QRect(0, 0, max(12, w - 31), 1000), wrap, text)
        has_meta = bool(mark.get("pin")) or (mark.get("kind") == "step" and int(mark.get("stepNumber") or 0) > 0)
        meta_extra = 19 if has_meta else 0
        h = min(math.ceil(6 * metrics.lineSpacing()) + 20 + meta_extra, max(36 + meta_extra, math.ceil(area.height()) + 20 + meta_extra))
        target = mark.get("targetRect") or mark.get("rect")
        if mark["kind"] == "arrow" and mark.get("start"):
            x, y = mark["start"]
            target = [x - 3, y - 3, 6, 6]
        if not target and mark.get("end") and mark.get("arrow"):
            x, y = mark["end"]
            target = [x - 3, y - 3, 6, 6]
        if target:
            box, side = marks_layout._place_pill_relative(
                target, w, h, screen, mark.get("placement"), blocked,
                gap=36 if mark.get("arrow") and mark["kind"] != "arrow" else 14)
            mark["placement"] = side
            if mark.get("arrow") and mark["kind"] != "arrow":
                start, end = marks_layout._connector_endpoints(box, target)
                mark["start"] = start
                mark["end"] = [max(3, min(width - 4, end[0])), max(3, min(height - 4, end[1]))]
        else:
            cx, cy = label[0] + label[2] / 2, label[1] + label[3] / 2
            box = marks_layout._clamp_rect(round(cx - w/2), round(cy - h/2), w, h, screen)
            if any(marks_layout._rects_overlap(box, other) for other in blocked):
                box, _ = marks_layout._place_pill_relative(
                    [cx - 3, cy - 3, 6, 6], w, h, screen, "auto", blocked, gap=14)
        mark["labelRect"] = box
        blocked.append(box)
    return output


def avoid_marks(dock, area, obstacles):
    """Temporarily slide the Agent Bar away from a target without changing its saved anchor."""
    x, y, w, h = dock
    l, t, width, height = area
    if not obstacles:
        return dock

    def score(rect):
        collisions = sum(marks_layout._rects_overlap(rect, block, pad=6) for block in obstacles)
        return collisions, abs(rect[0] - x) + abs(rect[1] - y)

    if score(dock)[0] == 0:
        return dock
    left, right = l + 12, l + width - w - 12
    top, bottom = t + 8, t + height - h - 16
    if right < left or bottom < top:
        return dock
    candidates = [dock]
    for xx in (x, left, right):
        for yy in (y, top, bottom, (top + bottom)//2):
            candidates.append((xx, yy, w, h))
    return min(candidates, key=score)


def _exclude_from_capture(window):
    """Exclude CtrlSpeak floating overlays from Win10 BitBlt/ImageGrab desktop capture."""
    if sys.platform != "win32":
        return False
    try:
        if QGuiApplication.platformName() == "offscreen":
            return False
        hwnd = int(window.winId() or 0)
        if not hwnd:
            return False
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def display_bounds(rect):
    # UIA returns physical pixels. On Windows, Qt scales screen sizes but
    # retains the native origin of each monitor, including negative origins.
    x, y, w, h = rect
    for screen in QGuiApplication.screens():
        native = screen.geometry()
        ratio = screen.devicePixelRatio()
        left, top = native.x(), native.y()
        if (left <= x < left + native.width() * ratio and
                top <= y < top + native.height() * ratio):
            return QRect(left + round((x - left) / ratio), top + round((y - top) / ratio),
                         max(1, round(w / ratio)), max(1, round(h / ratio)))
    return QRect()


def dock_rectangle(left, top, width, height, preferred_width=688, preferred_height=76):
    """Compute a monitor-clamped floating Agent Bar rectangle in Qt logical coordinates."""
    width = max(1, int(width))
    height = max(1, int(height))
    margin_x = 12 if width > 360 else 0
    margin_bottom = 16 if height > 200 else 0
    margin_top = 8 if height > 200 else 0
    w = max(1, min(int(preferred_width), width - margin_x * 2))
    h = max(1, min(int(preferred_height), height - margin_bottom - margin_top))
    x = int(left) + max(0, (width - w) // 2)
    y = int(top) + max(0, height - h - margin_bottom)
    x = max(int(left), min(x, int(left) + width - w))
    y = max(int(top), min(y, int(top) + height - h))
    return x, y, w, h


def anchored_dock_rectangle(left, top, width, height, preferred_width, preferred_height,
                            anchor_x, anchor_y, *, anchor_bottom=False):
    """Clamp a user-dragged Agent Bar anchor strictly inside a monitor's available workarea."""
    width = max(1, int(width))
    height = max(1, int(height))
    margin_x = 8 if width > 360 else 0
    margin_y = 8 if height > 200 else 0
    w = max(1, min(int(preferred_width), width - margin_x * 2))
    h = max(1, min(int(preferred_height), height - margin_y * 2))
    y_raw = int(anchor_y) - h if anchor_bottom else int(anchor_y)
    x = max(int(left), min(int(anchor_x), int(left) + width - w))
    y = max(int(top), min(y_raw, int(top) + height - h))
    return x, y, w, h


def _dock_flags(*, focusable=False):
    flags = Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
    if not focusable:
        flags |= Qt.WindowDoesNotAcceptFocus
    return flags


def _win32_handle(hwnd):
    if sys.platform == "win32":
        from ctypes import wintypes as w
        return w.HWND(int(hwnd))
    return int(hwnd)


def _hwnd_pid(user32, hwnd):
    pid = ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(_win32_handle(hwnd), ctypes.byref(pid))
    return int(pid.value)


def _hwnd_class(user32, hwnd):
    buf = ctypes.create_unicode_buffer(128)
    length = int(user32.GetClassNameW(_win32_handle(hwnd), buf, len(buf)) or 0)
    return buf.value[:length] if length > 0 else buf.value


def _hwnd_cloaked(dwmapi, hwnd):
    if dwmapi is None:
        return False
    try:
        flag = ctypes.c_ulong(0)
        hr = dwmapi.DwmGetWindowAttribute(_win32_handle(hwnd), _DWMWA_CLOAKED, ctypes.byref(flag), ctypes.sizeof(flag))
        return hr == 0 and bool(flag.value)
    except Exception:
        return False


def _hwnd_has_area(user32, hwnd):
    if not hasattr(user32, "GetWindowRect"):
        return True
    try:
        class _Rect(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
        rect = _Rect()
        if not user32.GetWindowRect(_win32_handle(hwnd), ctypes.byref(rect)):
            return False
        return rect.right > rect.left and rect.bottom > rect.top
    except Exception:
        return True


def _iter_top_level_hwnds(user32):
    found = []
    if sys.platform != "win32" or not hasattr(ctypes, "WINFUNCTYPE"):
        return found
    from ctypes import wintypes as w

    @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def collect(hwnd, _):
        if hwnd:
            found.append(int(hwnd))
        return True

    user32.EnumWindows(collect, 0)
    return found


def _is_valid_foreground_target(user32, dwmapi, hwnd, *, exclude_hwnd, own_pid, require_non_tool=False):
    hwnd_int = int(hwnd or 0)
    if not hwnd_int or hwnd_int == int(exclude_hwnd or 0):
        return False
    handle = _win32_handle(hwnd_int)
    if hasattr(user32, "IsWindow") and not user32.IsWindow(handle):
        return False
    if hasattr(user32, "IsWindowVisible") and not user32.IsWindowVisible(handle):
        return False
    if hasattr(user32, "IsIconic") and user32.IsIconic(handle):
        return False
    pid = _hwnd_pid(user32, hwnd_int)
    if not pid or pid == own_pid:
        return False
    if _hwnd_class(user32, hwnd_int) in _IGNORED_FOREGROUND_CLASSES:
        return False
    if require_non_tool:
        if hasattr(user32, "GetWindowLongW"):
            exstyle = int(user32.GetWindowLongW(handle, _GWL_EXSTYLE) or 0)
            if exstyle & (_WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE):
                return False
        if hasattr(user32, "GetWindowTextLengthW") and int(user32.GetWindowTextLengthW(handle) or 0) <= 0:
            return False
        if _hwnd_cloaked(dwmapi, hwnd_int):
            return False
        if not _hwnd_has_area(user32, hwnd_int):
            return False
    return True


def _capture_foreground_hwnd(exclude_hwnd=0, *, own_pid=None, user32=None, dwmapi=None, top_level_hwnds=None):
    """Capture the active external user window HWND, excluding CtrlSpeak and desktop/taskbar shells."""
    if user32 is None and sys.platform != "win32":
        return 0
    try:
        u = user32 if user32 is not None else ctypes.windll.user32
        d = dwmapi
        if d is None and user32 is None:
            d = getattr(ctypes.windll, "dwmapi", None)
        my_pid = os.getpid() if own_pid is None else int(own_pid)
        fg = int(u.GetForegroundWindow() or 0)
        if _is_valid_foreground_target(u, d, fg, exclude_hwnd=exclude_hwnd, own_pid=my_pid, require_non_tool=False):
            return fg
        candidates = top_level_hwnds if top_level_hwnds is not None else _iter_top_level_hwnds(u)
        for hwnd in candidates:
            if _is_valid_foreground_target(u, d, hwnd, exclude_hwnd=exclude_hwnd, own_pid=my_pid, require_non_tool=True):
                return int(hwnd)
        return 0
    except Exception:
        return 0


def _restore_foreground_hwnd(hwnd):
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        from ctypes import wintypes as w
        from utils.desktop_windows import _force_foreground
        user32 = ctypes.windll.user32
        target = w.HWND(int(hwnd))
        if not user32.IsWindow(target) or not user32.IsWindowVisible(target):
            return False
        if int(user32.GetForegroundWindow() or 0) == int(hwnd):
            return True
        if user32.SetForegroundWindow(target) and int(user32.GetForegroundWindow() or 0) == int(hwnd):
            return True
        _force_foreground(user32, target)
        return int(user32.GetForegroundWindow() or 0) == int(hwnd)
    except Exception:
        return False


def view(name, passive=False, *, exclude_from_capture=True):
    window = QQuickView()
    window.setFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                    Qt.WindowDoesNotAcceptFocus | (Qt.WindowTransparentForInput if passive else Qt.WindowFlags()))
    window.setColor(QColor("transparent"))
    window.setResizeMode(QQuickView.SizeRootObjectToView)
    window.setSource(QUrl.fromLocalFile(str(get_app_base_dir() / "ui/aurora" / name)))
    if window.status() == QQuickView.Error:
        raise RuntimeError(str(window.errors()))
    if exclude_from_capture:
        _exclude_from_capture(window)
    return window


class CommandPanel:
    def __init__(self, commands):
        self.commands = commands
        self.panel = view("CommandPanel.qml")
        self.outline = view("CommandHighlight.qml", True)
        self.panel.rootObject().approve.connect(commands.approve)
        self.panel.rootObject().dismiss.connect(commands.cancel)
        self.panel.rootObject().choose.connect(lambda n, i: commands.assistant.choose(n, i))
        self.dock = view("AssistantDock.qml")
        dock_root = self.dock.rootObject()
        dock_root.pause.connect(self._pause_dock)
        dock_root.listen.connect(lambda: commands.listen())
        dock_root.stop.connect(lambda: commands.configure(False, False, False, commands.key))
        dock_root.submitPrompt.connect(self._submit_prompt)
        dock_root.selectEngine.connect(self._select_engine)
        dock_root.selectRoute.connect(self._select_route)
        dock_root.dismissFallbackNotice.connect(self._dismiss_fallback_notice)
        dock_root.dismissVisionNotice.connect(self._dismiss_vision_notice)
        dock_root.requestFocus.connect(self._activate_dock_input)
        dock_root.dismissFocus.connect(self._dismiss_dock_input)
        dock_root.clearConversation.connect(self._clear_conversation)
        dock_root.clearAnnotations.connect(self._clear_annotations)
        dock_root.clearQueue.connect(self._clear_queue)
        dock_root.copyReply.connect(self._copy_reply)
        dock_root.readReply.connect(self._read_reply)
        dock_root.guideAction.connect(self._guide_action)
        dock_root.askOnlyRequested.connect(self._ask_only)
        dock_root.overrideListening.connect(self._override_listening_with_text)
        dock_root.startListeningFromInput.connect(self._start_listening_from_input)
        dock_root.dragStarted.connect(self._start_dock_drag)
        dock_root.dragMoved.connect(self._move_dock_drag)
        dock_root.dragEnded.connect(self._end_dock_drag)
        dock_root.resetAnchor.connect(self._reset_dock_anchor)
        dock_root.layoutChanged.connect(self._reposition_dock)
        self.dock.activeChanged.connect(self._on_dock_active_changed)
        self.pointer = view("AssistantCursor.qml", True)
        self.pointer.resize(96, 96)
        self.tracker = QTimer(self.pointer)
        self.tracker.timeout.connect(self._follow)
        self.tracker.setInterval(13)
        self.ripple = QTimer(self.pointer)
        self.ripple.setSingleShot(True)
        self.ripple.timeout.connect(self.pointer.hide)
        self.numbers = {}
        self.annotations = {}
        self._annotation_obstacles = {}
        self._annotation_screen_layout = None
        self.last = None
        self.screen = None
        self._dock_screen = None
        self._dock_anchors = {}  # screen_key -> (anchor_x, anchor_y, anchor_bottom)
        self._dragging_dock = False
        self._drag_offset = (0, 0)
        self._dock_focusable = False
        self._dock_was_active = False
        self._prev_hwnd = 0
        self._last_toggle_seq = getattr(commands, "agent_bar_toggle_seq", 0)
        self._last_pointer_seq = int(getattr(commands, "pointer_event_seq", 0) or 0)

    @staticmethod
    def _screen_key(screen):
        if screen is None:
            return ""
        g = screen.geometry()
        return f"{screen.name()}:{g.x()},{g.y()},{g.width()}x{g.height()}"

    @property
    def _dock_anchor(self):
        screen = self._dock_screen
        if screen is not None:
            saved = self._dock_anchors.get(self._screen_key(screen))
            if saved is not None:
                return (screen, saved[0], saved[1], saved[2])
        for cand in QGuiApplication.screens():
            saved = self._dock_anchors.get(self._screen_key(cand))
            if saved is not None:
                return (cand, saved[0], saved[1], saved[2])
        return None

    @_dock_anchor.setter
    def _dock_anchor(self, value):
        if value is None:
            if self._dock_screen is not None:
                self._dock_anchors.pop(self._screen_key(self._dock_screen), None)
            else:
                self._dock_anchors.clear()
            return
        screen, ax, ay, ab = value
        if screen is not None:
            self._dock_anchors[self._screen_key(screen)] = (ax, ay, ab)

    def _set_commands_attr(self, name, value):
        try:
            setattr(self.commands, name, value)
        except Exception:
            pass

    def _dock_win_id(self):
        try:
            return int(self.dock.winId() or 0)
        except Exception:
            return 0

    def _active_dock_screen(self, *, prefer_cursor=False):
        screens = QGuiApplication.screens()
        if prefer_cursor:
            screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
            self._dock_screen = screen
            return screen
        pinned = self._dock_focusable or bool(
            self.last and (self.last.get("runningTask") or self.last.get("phase") in WORKING_PHASES)
        )
        if self._dock_screen in screens and (pinned or self._screen_key(self._dock_screen) in self._dock_anchors):
            return self._dock_screen
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        self._dock_screen = screen
        return screen

    def _start_dock_drag(self):
        cursor = QCursor.pos()
        pos = self.dock.position()
        self._drag_offset = (cursor.x() - pos.x(), cursor.y() - pos.y())
        self._dragging_dock = True

    def _move_dock_drag(self):
        if not self._dragging_dock:
            return
        cursor = QCursor.pos()
        self.drag_dock_to(cursor.x() - self._drag_offset[0], cursor.y() - self._drag_offset[1], cursor_pos=cursor)

    def _end_dock_drag(self):
        self._dragging_dock = False

    def _reset_dock_anchor(self):
        screen = self._dock_screen or QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        if screen is not None:
            self._dock_anchors.pop(self._screen_key(screen), None)
        self._reposition_dock(prefer_cursor=True)

    def drag_dock_to(self, raw_x, raw_y, *, cursor_pos=None):
        """Move and persist the Agent Bar session anchor for this monitor, clamped inside its workarea."""
        screens = QGuiApplication.screens()
        screen = None
        if cursor_pos is not None:
            screen = QGuiApplication.screenAt(cursor_pos)
        if screen is None:
            for candidate in screens:
                area = candidate.geometry()
                if area.left() <= raw_x < area.left() + area.width() and area.top() <= raw_y < area.top() + area.height():
                    screen = candidate
                    break
        if screen is None:
            screen = self._dock_screen if self._dock_screen in screens else QGuiApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        root = self.dock.rootObject()
        pref_w = int(root.property("preferredWidth") or 688)
        pref_h = int(root.property("preferredHeight") or 76)
        x, y, w, h = anchored_dock_rectangle(
            area.x(), area.y(), area.width(), area.height(), pref_w, pref_h, raw_x, raw_y, anchor_bottom=False,
        )
        # Anchor to bottom edge when placed in the lower half so expanding reply
        # cards grow upward instead of overflowing behind the taskbar.
        anchor_bottom = (y + h / 2) >= (area.y() + area.height() / 2)
        anchor_y = y + h if anchor_bottom else y
        self._dock_screen = screen
        self._dock_anchors[self._screen_key(screen)] = (x, anchor_y, anchor_bottom)
        if self.dock.screen() is not screen:
            self.dock.setScreen(screen)
        self.dock.setGeometry(x, y, w, h)
        if self.dock.isVisible():
            origin = screen.geometry().topLeft()
            scale = screen.devicePixelRatio()
            self._set_commands_attr("dock_rect", (
                origin.x() + round((x - origin.x()) * scale),
                origin.y() + round((y - origin.y()) * scale),
                round(w * scale),
                round(h * scale),
            ))

    def _reposition_dock(self, *, prefer_cursor=False):
        if not self.last or not self.last.get("assistant"):
            return
        screen = self._active_dock_screen(prefer_cursor=prefer_cursor)
        if screen is None:
            return
        root = self.dock.rootObject()
        pref_w = int(root.property("preferredWidth") or 688)
        pref_h = int(root.property("preferredHeight") or 76)
        area = screen.availableGeometry()
        saved = self._dock_anchors.get(self._screen_key(screen))
        if saved is not None:
            anchor_x, anchor_y, anchor_bottom = saved
            x, y, w, h = anchored_dock_rectangle(
                area.x(), area.y(), area.width(), area.height(), pref_w, pref_h,
                anchor_x, anchor_y, anchor_bottom=anchor_bottom,
            )
        else:
            x, y, w, h = dock_rectangle(area.x(), area.y(), area.width(), area.height(), pref_w, pref_h)
        if not self._dragging_dock and screen in self._annotation_obstacles:
            x, y, w, h = avoid_marks((x, y, w, h), area.getRect(), self._annotation_obstacles[screen])
        if self.dock.screen() is not screen:
            self.dock.setScreen(screen)
        self.dock.setGeometry(x, y, w, h)
        if self.dock.isVisible():
            origin = screen.geometry().topLeft()
            scale = screen.devicePixelRatio()
            self._set_commands_attr("dock_rect", (
                origin.x() + round((x - origin.x()) * scale),
                origin.y() + round((y - origin.y()) * scale),
                round(w * scale),
                round(h * scale),
            ))
        else:
            self._set_commands_attr("dock_rect", None)

    def _set_dock_focusable(self, focusable, *, restore_prev=False):
        phase = (self.last or {}).get("phase", "idle")
        assistant_on = bool((self.last or {}).get("assistant"))
        if focusable and (not assistant_on or phase in WORKING_PHASES):
            focusable = False
        root = self.dock.rootObject()
        if focusable:
            speaker = getattr(self.commands, "speaker", None)
            if speaker is not None:
                speaker.stop()
            if not self._dock_focusable:
                self._prev_hwnd = _capture_foreground_hwnd(self._dock_win_id())
                self._dock_focusable = True
                self._dock_was_active = False
                self._set_commands_attr("dock_input_focused", True)
                self.dock.setFlags(_dock_flags(focusable=True))
                _exclude_from_capture(self.dock)
                root.setProperty("inputActive", True)
                self._reposition_dock(prefer_cursor=True)
                self.dock.show()
                _exclude_from_capture(self.dock)
                self.dock.raise_()
            self.dock.requestActivate()
            QMetaObject.invokeMethod(root, "focusInput")
            return
        if self._dock_focusable:
            self._dock_focusable = False
            self._dock_was_active = False
            self._set_commands_attr("dock_input_focused", False)
            root.setProperty("inputActive", False)
            QMetaObject.invokeMethod(root, "clearFocus")
            should_show = assistant_on and phase not in HIDE_DOCK_PHASES
            self.dock.setFlags(_dock_flags(focusable=False))
            _exclude_from_capture(self.dock)
            if should_show:
                self.dock.show()
                _exclude_from_capture(self.dock)
                self._reposition_dock()
            else:
                self.dock.hide()
                self._set_commands_attr("dock_rect", None)
        if restore_prev:
            prev, self._prev_hwnd = self._prev_hwnd, 0
            if not prev or not _restore_foreground_hwnd(prev):
                fallback = _capture_foreground_hwnd(self._dock_win_id())
                if fallback and fallback != prev:
                    _restore_foreground_hwnd(fallback)

    def _prepare_capture(self):
        prep = getattr(self.commands, "prepare_capture", None)
        if callable(prep):
            fg = None
            try:
                desktop = getattr(self.commands, "desktop", None)
                if desktop is not None and hasattr(desktop, "foreground"):
                    cand = desktop.foreground()
                    if cand is not None and getattr(cand, "pid", None) != os.getpid():
                        fg = cand
            except Exception:
                fg = None
            try:
                prep(fg)
            except TypeError:
                try:
                    prep()
                except Exception:
                    pass
            except Exception:
                pass

    def _activate_dock_input(self):
        if (self.last or {}).get("followupActive"):
            self._pause_dock()
        if not self._dock_focusable:
            self._prepare_capture()
        self._set_dock_focusable(True)

    def _dismiss_dock_input(self):
        self._set_dock_focusable(False, restore_prev=True)
        if self.last and self.last.get("visible") and not self.last.get("persistentCard"):
            cancel = getattr(self.commands, "cancel", None)
            if callable(cancel):
                cancel()

    def _clear_conversation(self):
        clearer = getattr(self.commands, "clear_conversation", None)
        if callable(clearer):
            clearer()
        else:
            cancel = getattr(self.commands, "cancel", None)
            if callable(cancel):
                cancel()
        self.refresh()

    def _clear_annotations(self):
        clearer = getattr(self.commands, "clear_annotations", None)
        if callable(clearer):
            clearer()
        self._annotations([])
        self.refresh()

    def _clear_queue(self):
        clearer = getattr(self.commands, "clear_queue", None)
        if callable(clearer):
            try:
                clearer()
            except Exception:
                pass
        self.refresh()

    def _ask_only(self, enabled):
        if self.commands.set_ask_only(enabled):
            if not enabled:
                # A draft composed in read-only mode must never become a command.
                self.dock.rootObject().clearPrompt()
            self.refresh()

    def _guide_action(self, action):
        if self._dock_focusable:
            self._set_dock_focusable(False, restore_prev=True)
        handler = getattr(self.commands, "guide_action", None)
        if callable(handler):
            handler(action)
        self.refresh()

    def _read_reply(self):
        speaker = getattr(self.commands, "speaker", None)
        if speaker is None:
            return
        if speaker.active:
            speaker.stop()
        else:
            self.commands.read_reply()
        self.refresh()

    def _copy_reply(self, text):
        value = str(text or "")
        if not value:
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(value)

    def _start_listening_from_input(self):
        self._set_dock_focusable(False, restore_prev=True)
        listener = getattr(self.commands, "listen", None)
        if callable(listener):
            listener()
        self.refresh()

    def _pause_dock(self, number=None):
        pause_request = getattr(self.commands, "pause_from_bar", None)
        if callable(pause_request):
            pause_request((self.last or {}).get("number") if number is None else number)
            self.refresh()
            return
        pause = getattr(self.commands, "pause_listening", None)
        was_listening = self.last and (self.last.get("phase") == "listening" or self.last.get("followupActive"))
        if not (was_listening and callable(pause) and pause()):
            self.commands.cancel()
        self.refresh()

    def _override_listening_with_text(self, initial_text=""):
        pause = getattr(self.commands, "pause_listening", None)
        if not callable(pause) or not pause():
            self.commands.cancel()
        self.refresh()
        if self.last and self.last.get("phase") == "listening":
            self.last = dict(self.last, phase="idle", visible=False, handsFree=False)
            self.dock.rootObject().setProperty("info", self.last)
        self._set_dock_focusable(True)
        text = str(initial_text or "")
        if text:
            root = self.dock.rootObject()
            if hasattr(root, "seedPrompt"):
                root.seedPrompt(text)

    def _on_dock_active_changed(self):
        active = self.dock.isActive()
        if active:
            self._dock_was_active = True
        elif self._dock_was_active and self._dock_focusable:
            self._dock_was_active = False
            self._set_dock_focusable(False, restore_prev=False)

    def _submit_prompt(self, text):
        prompt = str(text or "").strip()
        if not prompt:
            return
        root = self.dock.rootObject()
        root.setProperty("pickerOpen", False)
        # Always restore non-activating focus and hand foreground back to the
        # user's target app before run_text() inspects desktop.foreground().
        self._set_dock_focusable(False, restore_prev=True)
        runner = getattr(self.commands, "run_text", None)
        if callable(runner) and runner(prompt):
            QMetaObject.invokeMethod(root, "clearPrompt")
        self.refresh()

    def _select_engine(self, provider, model):
        setter = getattr(self.commands, "set_task_provider", None)
        if callable(setter):
            try:
                setter(str(provider or ""), str(model or "") or None, persist=True)
            except TypeError:
                try:
                    setter(str(provider or ""), str(model or "") or None)
                except Exception:
                    pass
            except Exception:
                pass
        self.refresh()

    def _select_route(self, route_id, mode=""):
        selector = getattr(self.commands, "select_agent_route", None)
        if callable(selector):
            rid = "" if str(mode or "").lower() == "auto" else str(route_id or "")
            try:
                selector(rid)
            except Exception:
                pass
        self.refresh()

    def _dismiss_fallback_notice(self):
        dismisser = getattr(self.commands, "dismiss_fallback_notice", None)
        if callable(dismisser):
            try:
                dismisser()
            except Exception:
                pass
        self.refresh()

    def _dismiss_vision_notice(self):
        dismisser = getattr(self.commands, "dismiss_vision_notice", None)
        if callable(dismisser):
            try:
                dismisser()
            except Exception:
                pass
        self.refresh()

    def toggle_agent_bar(self):
        """Summon and focus the Agent Bar on the active cursor screen, or release focus if already focused."""
        if not self.last or not self.last.get("assistant"):
            return False
        phase = self.last.get("phase", "idle")
        if phase in HIDE_DOCK_PHASES:
            return False
        if phase == "listening" or self.last.get("followupActive"):
            self._override_listening_with_text("")
            self._prepare_capture()
            return True
        if self.dock.isVisible() and self._dock_focusable:
            self._set_dock_focusable(False, restore_prev=True)
            return True
        if phase in WORKING_PHASES:
            self._reposition_dock(prefer_cursor=True)
            self.dock.show()
            return True
        self._prepare_capture()
        self._set_dock_focusable(True)
        return True

    def _follow(self):
        pos = QCursor.pos()
        self.pointer.setPosition(pos.x() - 48, pos.y() - 48)

    def _show_pointer_at(self, target_px, kind, event_seq, reduced_motion):
        """Show the click-through Aurora pointer arrow directly at physical `(px, py)` with click ripple."""
        pos = None
        if isinstance(target_px, (list, tuple)) and len(target_px) == 2:
            try:
                rect = display_bounds((float(target_px[0]), float(target_px[1]), 1, 1))
                if rect.isValid():
                    pos = rect.topLeft()
            except Exception:
                pos = None
        if pos is None:
            pos = QCursor.pos()
        clean_kind = str(kind or "move").lower()
        is_click = clean_kind in ("click", "double", "rightclick", "drag")
        self.tracker.stop()
        self.pointer.setPosition(pos.x() - 48, pos.y() - 48)
        root = self.pointer.rootObject()
        root.setProperty("reducedMotion", bool(reduced_motion))
        root.setProperty("kind", clean_kind)
        root.setProperty("landed", is_click)
        root.setProperty("eventSeq", int(event_seq))
        _exclude_from_capture(self.pointer)
        self.pointer.show()
        _ensure_click_through(self.pointer)
        linger_ms = (260 if reduced_motion else 650) if is_click else (220 if reduced_motion else 480)
        self.ripple.start(linger_ms)

    def _assistant(self, info):
        if not info.get("assistant"):
            self._set_dock_focusable(False, restore_prev=False)
            self.dock.hide()
            # A hidden QML window retains its properties until explicitly cleared.
            self.dock.rootObject().setProperty("info", {})
            self._set_commands_attr("dock_rect", None)
            self._annotations([])
            self.pointer.hide()
            self.tracker.stop()
            self.ripple.stop()
            return
        if info.get("phase") in WORKING_PHASES and self._dock_focusable:
            self._set_dock_focusable(False, restore_prev=False)
        self.dock.rootObject().setProperty("info", info)
        if info["phase"] in HIDE_DOCK_PHASES:
            self.dock.hide()
            self._set_commands_attr("dock_rect", None)
        else:
            self._reposition_dock()
            self.dock.show()
            _exclude_from_capture(self.dock)
            self._reposition_dock()
        ptr_seq = int(info.get("pointerEventSeq") or 0)
        if ptr_seq > 0 and ptr_seq != self._last_pointer_seq:
            self._last_pointer_seq = ptr_seq
            self._show_pointer_at(
                info.get("pointerTarget"),
                info.get("pointerKind", "move"),
                ptr_seq,
                info.get("reducedMotion"),
            )
        elif info["phase"] == "aiming" and info["visible"]:
            self.ripple.stop()
            self._follow()
            self.pointer.rootObject().setProperty("reducedMotion", bool(info.get("reducedMotion")))
            self.pointer.rootObject().setProperty("kind", str(info.get("pointerKind") or "move"))
            self.pointer.rootObject().setProperty("landed", False)
            _exclude_from_capture(self.pointer)
            self.pointer.show()
            _ensure_click_through(self.pointer)
            self.tracker.start()
        elif self.tracker.isActive():
            self.tracker.stop()
            if info["phase"] in ("checking", "result") and info["visible"]:
                # Reaching a point and verifying the result are different events.
                # Show one location pulse, even if the next observation has begun.
                self._follow()
                self.pointer.rootObject().setProperty("kind", str(info.get("pointerKind") or "click"))
                self.pointer.rootObject().setProperty("landed", True)
                self.ripple.start(220 if info.get("reducedMotion") else 620)
            else:
                self.pointer.hide()
        elif self.ripple.isActive() and not info["visible"] and ptr_seq == 0:
            self.ripple.stop()
            self.pointer.hide()

    def _numbers(self, points):
        groups = {}
        for number, (x, y) in enumerate(points, 1):
            rect = display_bounds((x, y, 1, 1))
            if not rect.isValid():
                continue
            screen = QGuiApplication.screenAt(rect.topLeft())
            if screen:
                p = rect.topLeft() - screen.geometry().topLeft()
                groups.setdefault(screen, []).append(dict(number=number, x=p.x(), y=p.y()))
        for screen in self.numbers.keys() - groups.keys():
            old = self.numbers.pop(screen)
            old.hide()
            old.deleteLater()
        for screen, group in groups.items():
            if screen not in self.numbers:
                self.numbers[screen] = view("AssistantNumbers.qml", True)
            window = self.numbers[screen]
            window.setScreen(screen)
            window.setGeometry(screen.geometry())
            window.rootObject().setProperty("points", group)
            window.show()
            _ensure_click_through(window)

    def _annotations(self, items):
        groups = project_annotations_to_screens(items or [], QGuiApplication.screens())
        self._annotation_obstacles.clear()
        for screen in list(self.annotations.keys() - groups.keys()):
            old = self.annotations.pop(screen)
            old.rootObject().setProperty("marks", [])
            old.hide()
            old.deleteLater()
        for screen, group in groups.items():
            geometry = screen.geometry()
            group = layout_annotation_labels(group, geometry.width(), geometry.height())
            self._annotation_obstacles[screen] = [
                [geometry.x() + box[0], geometry.y() + box[1], box[2], box[3]]
                for m in group for box in (m.get("rect") or m.get("targetRect"), m.get("labelRect"))
                if box
            ]
            if screen not in self.annotations:
                self.annotations[screen] = view("AssistantAnnotations.qml", True, exclude_from_capture=False)
            window = self.annotations[screen]
            window.setScreen(screen)
            window.setGeometry(screen.geometry())
            window.rootObject().setProperty("reducedMotion", bool((self.last or {}).get("reducedMotion")))
            window.rootObject().setProperty("marks", group)
            window.show()
            _ensure_click_through(window)
            _exclude_annotations_from_capture(window)

    def grab_annotations(self):
        """Capture rendered annotation overlay QImages per active screen (for visual tests)."""
        frames = {}
        for idx, (screen, window) in enumerate(self.annotations.items()):
            if window.isVisible():
                key = str(screen.name() or f"screen-{idx}")
                frames[key] = window.grabWindow()
        return frames

    def refresh(self):
        info = self.commands.snapshot()
        if info.get("annotations"):
            layout = tuple((s.name(), s.geometry().getRect(), s.devicePixelRatio())
                           for s in QGuiApplication.screens())
            if (self._annotation_screen_layout is not None and layout != self._annotation_screen_layout
                    and info["annotations"] == (self.last or {}).get("annotations")):
                # Do not guess where an old pointer went after a DPI or display change.
                self.commands.marks_after_input()
                info = self.commands.snapshot()
            self._annotation_screen_layout = layout
        else:
            self._annotation_screen_layout = None
        if info.get("assistant"):
            # Short-lived dock text stays outside snapshot(), activity history, and logs.
            card_fn = getattr(self.commands, "conversation_card", None)
            card = card_fn() if callable(card_fn) else None
            if isinstance(card, dict):
                info["agentReply"] = str(card.get("reply") or "")
                info["earlierReplies"] = list(card.get("earlierReplies") or [])[:2]
                if card.get("replyKind") is not None:
                    info["replyKind"] = str(card.get("replyKind") or "")
                info["awaitingReply"] = bool(card.get("awaitingReply", info.get("awaitingReply", False)))
                info["pausedTask"] = bool(card.get("pausedTask", info.get("pausedTask", False)))
                info["persistentCard"] = bool(card.get("persistentCard", info.get("persistentCard", False)))
                info["hasConversation"] = bool(card.get("hasConversation", info.get("hasConversation", False)))
                if "turns" in card:
                    info["conversationTurns"] = int(card.get("turns") or 0)
            else:
                info.setdefault("agentReply", str(getattr(self.commands, "agent_reply", "") or ""))
                info.setdefault("replyKind", "")
                info.setdefault("awaitingReply", info["replyKind"] == "question")
                info.setdefault("pausedTask", info["replyKind"] == "paused")
                info.setdefault("persistentCard", info["replyKind"] in ("question", "reply", "paused"))
                info.setdefault("hasConversation", bool(info["persistentCard"]))
            info["heard"] = ("" if info.get("taskPhase") else
                             getattr(self.commands, "task_detail", "") or getattr(self.commands, "heard", ""))
            info["batchStep"] = int(info.get("batchStep") or 0)
            info["batchTotal"] = int(info.get("batchTotal") or 0)
            info["batchLabel"] = str(info.get("batchLabel") or "")
            info["elevatedNotice"] = str(info.get("elevatedNotice") or "")
            info["agentRouteId"] = str(info.get("agentRouteId") or "")
            info["agentRouteLabel"] = str(info.get("agentRouteLabel") or "")
            info["agentModelLabel"] = str(info.get("agentModelLabel") or "")
            info["agentRoutingMode"] = str(info.get("agentRoutingMode") or "auto")
            info["fallbackNotice"] = str(info.get("fallbackNotice") or "")
            info["visionNotice"] = str(info.get("visionNotice") or "")
            info["approvalMode"] = str(info.get("approvalMode") or "dangerous")
            raw_routes = info.get("agentRoutes")
            info["agentRoutes"] = list(raw_routes) if isinstance(raw_routes, (list, tuple)) else []
            raw_recent = info.get("recentRuns")
            info["recentRuns"] = list(raw_recent) if isinstance(raw_recent, (list, tuple)) else []
            q_fn = getattr(self.commands, "queue_state", None)
            q_state = q_fn() if callable(q_fn) else None
            if isinstance(q_state, dict):
                raw_q = q_state.get("queuedPrompts")
                info["queuedPrompts"] = list(raw_q) if isinstance(raw_q, (list, tuple)) else []
            else:
                raw_q = info.get("queuedPrompts")
                info["queuedPrompts"] = list(raw_q) if isinstance(raw_q, (list, tuple)) else []
            info["queuedCount"] = max(int(info.get("queuedCount") or 0), len(info["queuedPrompts"]))
            raw_pt = info.get("pointerTarget")
            if raw_pt is None:
                raw_pt = getattr(self.commands, "pointer_target", None)
            info["pointerTarget"] = list(raw_pt) if isinstance(raw_pt, (list, tuple)) and len(raw_pt) == 2 else None
            info["pointerKind"] = str(info.get("pointerKind") or getattr(self.commands, "pointer_kind", "") or "move")
            info["pointerEventSeq"] = int(info.get("pointerEventSeq") or getattr(self.commands, "pointer_event_seq", 0) or 0)
            ph_fn = getattr(self.commands, "prompt_history_state", None)
            ph = ph_fn() if callable(ph_fn) else None
            if isinstance(ph, dict):
                raw_prompts = ph.get("promptHistory")
                info["promptHistory"] = list(raw_prompts) if isinstance(raw_prompts, (list, tuple)) else []
                info["lastPrompt"] = str(ph.get("lastPrompt") or "")
            else:
                raw_prompts = info.get("promptHistory")
                info["promptHistory"] = list(raw_prompts) if isinstance(raw_prompts, (list, tuple)) else []
                info["lastPrompt"] = str(info.get("lastPrompt") or "")
            anns = info.get("annotations") or []
            pin_count = int(info.get("pinnedAnnotationCount") or sum(1 for a in anns if isinstance(a, dict) and a.get("pin")))
            info["pinnedAnnotationCount"] = pin_count
            info["hasPinnedAnnotations"] = bool(info.get("hasPinnedAnnotations", False)) or pin_count > 0
            if info["phase"] == "listening" and info["heard"] and info.get("history"):
                info["message"] = info["history"][0]["result"]
        if info.get("assistant") and info["phase"] == "listening":
            self.dock.rootObject().setProperty("level", getattr(self.commands, "level", 0.))
        toggle_seq = getattr(self.commands, "agent_bar_toggle_seq", 0)
        toggled = toggle_seq != self._last_toggle_seq
        if toggled:
            self._last_toggle_seq = toggle_seq
        if info == self.last:
            if (info.get("assistant") and info.get("phase") not in HIDE_DOCK_PHASES
                    and not self.dock.isVisible()):
                self._reposition_dock()
                self.dock.show()
                _exclude_from_capture(self.dock)
                self._reposition_dock()
            if toggled:
                self.toggle_agent_bar()
            return
        if (not toggled and info.get("taskPhase") and self.last and self.dock.isVisible()
                and info.get("taskSeconds") != self.last.get("taskSeconds")
                and info == {**self.last, "taskSeconds": info["taskSeconds"]}):
            # An elapsed-time tick must not wake the pointer, reposition the bar
            # or touch the foreground window while an app processes a command.
            self.last = info
            self.dock.rootObject().setProperty("info", info)
            return
        if info.get("numbers") != (self.last or {}).get("numbers"):
            self._numbers(info.get("numbers") or [])
        old = self.last or {}
        self.last = info
        if (info.get("annotations") != old.get("annotations")
                or (info.get("annotations") and info.get("reducedMotion") != old.get("reducedMotion"))):
            self._annotations(info.get("annotations") or [])
        self._assistant(info)
        if toggled:
            self.toggle_agent_bar()
        if not info["visible"] or (info.get("assistant") and info["phase"] in ("listening", "result", "aiming", "checking", "recognizing")):
            if info.get("assistant") and info.get("rect") and info["phase"] == "result":
                self.outline.setGeometry(display_bounds(info["rect"]).adjusted(-5, -5, 5, 5))
                self.outline.show()
                _ensure_click_through(self.outline)
                self.panel.hide()
                return
            self.panel.hide()
            self.outline.hide()
            self.commands.panel = None
            return
        if not self.panel.isVisible() or self.screen not in QGuiApplication.screens():
            self.screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        area = self.screen.availableGeometry()
        review = info["phase"] in ("review", "verify")
        multi = len(info.get("steps", [])) > 1
        w, h = min(430, area.width()), (245 if multi else 188) if review else 166
        if info.get("runningTask") and review:
            h = 284 if len(info.get("message", "")) > 120 else 248
        if info.get("choices"):
            review = True
            h = 144 + 47 * len(info["choices"])
        rect = display_bounds(info["rect"]) if info["rect"] else QRect()
        dock_rect = (
            self.dock.geometry()
            if (self.dock.isVisible() and self.dock.screen() == self.screen)
            else QRect()
        )
        x, y = _position_review_panel(area, w, h, rect, dock_rect)
        panel_info = dict(info)
        for field in ("agentReply", "earlierReplies", "heard", "promptHistory", "lastPrompt", "queuedPrompts"):
            panel_info.pop(field, None)
        self.panel.rootObject().setProperty("info", panel_info)
        self.panel.setGeometry(x, y, w, h)
        self.panel.show()
        _exclude_from_capture(self.panel)
        origin = self.screen.geometry().topLeft()
        scale = self.screen.devicePixelRatio()
        self.commands.panel = (origin.x() + round((x - origin.x()) * scale), origin.y() + round((y - origin.y()) * scale),
                               round(w * scale), round(h * scale)) if review else None
        if rect.isValid():
            self.outline.setGeometry(rect.adjusted(-5, -5, 5, 5))
            self.outline.show()
            _ensure_click_through(self.outline)
        else:
            self.outline.hide()

    def dispose(self):
        self._set_dock_focusable(False, restore_prev=False)
        self._set_commands_attr("dock_rect", None)
        self._numbers([])
        self._annotations([])
        self.ripple.stop()
        self.tracker.stop()
        for window in (self.panel, self.outline, self.dock, self.pointer):
            window.hide()
            window.deleteLater()
