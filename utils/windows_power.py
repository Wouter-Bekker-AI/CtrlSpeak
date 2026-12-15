"""Suspend/resume notification for the tray client, even with its management window hidden.

Own a tiny invisible Win32 window on the GUI main message-pump thread. Do not
subclass the toolkit's own HWND: its wrapper can change independently of the tray.
No GUI, keyboard, network, or blocking work runs in the native callback.
"""
from __future__ import annotations

import ctypes
import logging
import time

log = logging.getLogger(__name__)
WM_POWERBROADCAST = 0x0218
PBT_APMSUSPEND = 0x04
PBT_APMRESUMESUSPEND = 0x07
PBT_APMRESUMEAUTOMATIC = 0x12


class ResumeEdge:
    """Coalesce automatic/user notifications for one wake; not a timer polling for sleep."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._automatic = False
        self._last = None
        self._pending = False

    def observe(self, event: int) -> None:
        if event == PBT_APMSUSPEND:
            self._automatic = False
            self._last = None
            self._pending = False
            return
        if event not in (PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND):
            return
        # A normal wake delivers AUTOMATIC first, then possibly a user
        # confirmation considerably later. It is not a second wake.
        if event == PBT_APMRESUMESUSPEND and self._automatic:
            return
        now = self._clock()
        self._automatic = event == PBT_APMRESUMEAUTOMATIC
        if self._last is None or now - self._last > 2.0:
            self._pending = True
        self._last = now

    def take(self) -> bool:
        pending, self._pending = self._pending, False
        return pending


class WindowsPowerMonitor:
    """Create, pump and close on the UI thread. Nothing is visible or focusable."""

    # A native callback must outlive every reference held by Windows, even
    # if destruction fails. Normally close() releases this entry immediately.
    _owners: dict[int, WindowsPowerMonitor] = {}

    def __init__(self):
        from ctypes import wintypes as w

        self.edge = ResumeEdge()
        self.hwnd = None
        self._registration = None
        user = ctypes.WinDLL("user32", use_last_error=True)
        controls = ctypes.WinDLL("comctl32", use_last_error=True)
        size, result = ctypes.c_size_t, ctypes.c_ssize_t
        subclass = ctypes.WINFUNCTYPE(result, w.HWND, w.UINT, size, result, size, size)

        def bind(dll, name, returns, *args):
            fn = getattr(dll, name)
            fn.restype, fn.argtypes = returns, args
            return fn

        create = bind(user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR,
                      w.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                      w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
        self._destroy = bind(user, "DestroyWindow", w.BOOL, w.HWND)
        register = bind(user, "RegisterSuspendResumeNotification", w.HANDLE, w.HANDLE, w.DWORD)
        self._unregister = bind(user, "UnregisterSuspendResumeNotification", w.BOOL, w.HANDLE)
        install = bind(controls, "SetWindowSubclass", w.BOOL, w.HWND, subclass, size, size)
        default = bind(controls, "DefSubclassProc", result, w.HWND, w.UINT, size, result)

        @subclass
        def receive(hwnd, message, wparam, lparam, _id, _ref):
            if message == 0x0082:  # WM_NCDESTROY; an external WM_CLOSE is possible.
                # Never later destroy a recycled HWND. Keep this callback
                # strongly referenced while the native subclass chain unwinds.
                self.hwnd = None
                self._owners.pop(hwnd, None)
            if message == WM_POWERBROADCAST and wparam in (
                PBT_APMSUSPEND, PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND,
            ):
                self.edge.observe(wparam)
                return 1
            return default(hwnd, message, wparam, lparam)

        self._proc = receive
        # WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, WS_POPUP (without WS_VISIBLE).
        self.hwnd = create(0x08000080, "STATIC", "CtrlSpeak power notifications",
                           0x80000000, 0, 0, 0, 0, None, None, None, None)
        if not self.hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        self._owners[self.hwnd] = self
        try:
            if not install(self.hwnd, self._proc, 1, 0):
                raise OSError("Unable to attach the Windows power notification handler")
            self._registration = register(self.hwnd, 0)  # DEVICE_NOTIFY_WINDOW_HANDLE
            if not self._registration:
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._registration:
            if not self._unregister(self._registration):
                log.warning("Unable to unregister Windows power notifications")
            self._registration = None
        if self.hwnd:
            if not self._destroy(self.hwnd):
                log.warning("Unable to destroy the Windows power window")
                return
            if self.hwnd:  # Partial initialization: subclass not installed.
                self._owners.pop(self.hwnd, None)
                self.hwnd = None
        self._proc = None
