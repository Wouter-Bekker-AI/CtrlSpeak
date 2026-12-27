"""Qt-owned, non-activating review panel, floating Agent Bar, and transparent highlight."""
from __future__ import annotations

import ctypes
import os
import sys

from PySide6.QtCore import QMetaObject, QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QCursor, QGuiApplication
from PySide6.QtQuick import QQuickView

from utils.config_paths import get_app_base_dir

WORKING_PHASES = frozenset({"listening", "recognizing", "checking", "aiming", "running", "review", "verify", "choose"})
HIDE_DOCK_PHASES = frozenset({"choose", "review", "aiming", "verify"})
WDA_EXCLUDEFROMCAPTURE = 0x11
_IGNORED_FOREGROUND_CLASSES = frozenset({
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Progman",
    "WorkerW",
    "NotifyIconOverflowWindow",
})
_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_DWMWA_CLOAKED = 14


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


def view(name, passive=False):
    window = QQuickView()
    window.setFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                    Qt.WindowDoesNotAcceptFocus | (Qt.WindowTransparentForInput if passive else Qt.WindowFlags()))
    window.setColor(QColor("transparent"))
    window.setResizeMode(QQuickView.SizeRootObjectToView)
    window.setSource(QUrl.fromLocalFile(str(get_app_base_dir() / "ui/aurora" / name)))
    if window.status() == QQuickView.Error:
        raise RuntimeError(str(window.errors()))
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
        dock_root.pause.connect(commands.cancel)
        dock_root.listen.connect(lambda: commands.listen())
        dock_root.stop.connect(lambda: commands.configure(False, False, False, commands.key))
        dock_root.submitPrompt.connect(self._submit_prompt)
        dock_root.selectEngine.connect(self._select_engine)
        dock_root.requestFocus.connect(self._activate_dock_input)
        dock_root.dismissFocus.connect(self._dismiss_dock_input)
        dock_root.clearConversation.connect(self._clear_conversation)
        dock_root.copyReply.connect(self._copy_reply)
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
        self.last = None
        self.screen = None
        self._dock_screen = None
        self._dock_anchor = None  # (screen, anchor_x, anchor_y, anchor_bottom)
        self._dragging_dock = False
        self._drag_offset = (0, 0)
        self._dock_focusable = False
        self._dock_was_active = False
        self._prev_hwnd = 0
        self._last_toggle_seq = getattr(commands, "agent_bar_toggle_seq", 0)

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
        if self._dock_anchor is not None and self._dock_anchor[0] in screens:
            self._dock_screen = self._dock_anchor[0]
            return self._dock_screen
        pinned = self._dock_focusable or bool(
            self.last and (self.last.get("runningTask") or self.last.get("phase") in WORKING_PHASES)
        )
        if not prefer_cursor and pinned and self._dock_screen in screens:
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
        self._dock_anchor = None
        self._reposition_dock(prefer_cursor=True)

    def drag_dock_to(self, raw_x, raw_y, *, cursor_pos=None):
        """Move and persist the Agent Bar session anchor, clamped inside the target monitor workarea."""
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
        self._dock_anchor = (screen, x, anchor_y, anchor_bottom)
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
        if self._dock_anchor is not None and self._dock_anchor[0] is screen:
            _, anchor_x, anchor_y, anchor_bottom = self._dock_anchor
            x, y, w, h = anchored_dock_rectangle(
                area.x(), area.y(), area.width(), area.height(), pref_w, pref_h,
                anchor_x, anchor_y, anchor_bottom=anchor_bottom,
            )
        else:
            x, y, w, h = dock_rectangle(area.x(), area.y(), area.width(), area.height(), pref_w, pref_h)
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

    def _activate_dock_input(self):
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

    def _override_listening_with_text(self, initial_text=""):
        cancel = getattr(self.commands, "cancel", None)
        if callable(cancel):
            cancel()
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

    def toggle_agent_bar(self):
        """Summon and focus the Agent Bar on the active cursor screen, or release focus if already focused."""
        if not self.last or not self.last.get("assistant"):
            return False
        phase = self.last.get("phase", "idle")
        if phase in HIDE_DOCK_PHASES:
            return False
        if phase == "listening":
            self._override_listening_with_text("")
            return True
        if self.dock.isVisible() and self._dock_focusable:
            self._set_dock_focusable(False, restore_prev=True)
            return True
        if phase in WORKING_PHASES:
            self._reposition_dock(prefer_cursor=True)
            self.dock.show()
            return True
        self._set_dock_focusable(True)
        return True

    def _follow(self):
        pos = QCursor.pos()
        self.pointer.setPosition(pos.x() - 48, pos.y() - 48)

    def _assistant(self, info):
        if not info.get("assistant"):
            self._set_dock_focusable(False, restore_prev=False)
            self.dock.hide()
            self._set_commands_attr("dock_rect", None)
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
        if info["phase"] == "aiming" and info["visible"]:
            self.ripple.stop()
            self._follow()
            self.pointer.rootObject().setProperty("landed", False)
            _exclude_from_capture(self.pointer)
            self.pointer.show()
            _exclude_from_capture(self.pointer)
            self.tracker.start()
        elif info["phase"] == "checking" and info.get("runningTask"):
            self.tracker.stop()
            self.ripple.stop()
            self.pointer.hide()
        elif self.tracker.isActive():
            self.tracker.stop()
            self._follow()
            self.pointer.rootObject().setProperty("landed", True)
            self.ripple.start(700)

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

    def refresh(self):
        info = self.commands.snapshot()
        if info.get("assistant"):
            # Short-lived dock text stays outside snapshot(), activity history, and logs.
            card_fn = getattr(self.commands, "conversation_card", None)
            card = card_fn() if callable(card_fn) else None
            if isinstance(card, dict):
                info["agentReply"] = str(card.get("reply") or "")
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
            info["heard"] = getattr(self.commands, "task_detail", "") or getattr(self.commands, "heard", "")
            if info["phase"] == "listening" and info["heard"] and info.get("history"):
                info["message"] = info["history"][0]["result"]
        if info.get("assistant") and info["phase"] == "listening":
            self.dock.rootObject().setProperty("level", getattr(self.commands, "level", 0.))
        toggle_seq = getattr(self.commands, "agent_bar_toggle_seq", 0)
        toggled = toggle_seq != self._last_toggle_seq
        if toggled:
            self._last_toggle_seq = toggle_seq
        if info == self.last:
            if toggled:
                self.toggle_agent_bar()
            return
        if info.get("numbers") != (self.last or {}).get("numbers"):
            self._numbers(info.get("numbers") or [])
        self.last = info
        self._assistant(info)
        if toggled:
            self.toggle_agent_bar()
        if not info["visible"] or (info.get("assistant") and info["phase"] in ("listening", "result", "aiming", "checking", "recognizing")):
            if info.get("assistant") and info.get("rect") and info["phase"] == "result":
                self.outline.setGeometry(display_bounds(info["rect"]).adjusted(-5, -5, 5, 5))
                self.outline.show()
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
            h = 264
        if info.get("choices"):
            review = True
            h = 144 + 47 * len(info["choices"])
        rect = display_bounds(info["rect"]) if info["rect"] else QRect()
        x, y = area.right() - w - 18, area.bottom() - h - 18
        if rect.isValid() and rect.intersects(QRect(x, y, w, h)):
            y = area.top() + 18
        self.panel.rootObject().setProperty("info", info)
        self.panel.setGeometry(x, y, w, h)
        self.panel.show()
        origin = self.screen.geometry().topLeft()
        scale = self.screen.devicePixelRatio()
        self.commands.panel = (origin.x() + round((x - origin.x()) * scale), origin.y() + round((y - origin.y()) * scale),
                               round(w * scale), round(h * scale)) if review else None
        if rect.isValid():
            self.outline.setGeometry(rect.adjusted(-5, -5, 5, 5))
            self.outline.show()
        else:
            self.outline.hide()

    def dispose(self):
        self._set_dock_focusable(False, restore_prev=False)
        self._set_commands_attr("dock_rect", None)
        self._numbers([])
        self.ripple.stop()
        self.tracker.stop()
        for window in (self.panel, self.outline, self.dock, self.pointer):
            window.hide()
            window.deleteLater()
