"""Edges and exact-window synthetic delivery. Never suspend or broadcast system-wide."""
import ctypes
import sys

import pytest

from utils.windows_power import (
    PBT_APMRESUMEAUTOMATIC as AUTOMATIC,
    PBT_APMRESUMESUSPEND as USER,
    PBT_APMSUSPEND as SUSPEND,
    ResumeEdge, WindowsPowerMonitor, WM_POWERBROADCAST,
)

pytestmark = pytest.mark.core_headless


def test_wake_pair_is_one_edge_even_if_user_returns_much_later():
    clock = [50.]
    edge = ResumeEdge(lambda: clock[0])
    edge.observe(SUSPEND)
    assert not edge.take()
    edge.observe(AUTOMATIC)
    assert edge.take() and not edge.take()
    edge.observe(AUTOMATIC)  # second copy in the same pump
    assert not edge.take()
    clock[0] += 1800.
    edge.observe(USER)
    assert not edge.take()
    edge.observe(AUTOMATIC)  # another wake with no delivered suspend
    assert edge.take()


def test_user_only_wake_and_rapid_separate_suspend_cycles():
    edge = ResumeEdge(lambda: 1.0)
    edge.observe(0xA)  # battery/AC status changed, not a sleep transition
    assert not edge.take()
    edge.observe(USER)
    edge.observe(AUTOMATIC)
    assert edge.take() and not edge.take()
    for _ in range(2):
        edge.observe(SUSPEND)
        edge.observe(USER)
        assert edge.take()


@pytest.mark.skipif(sys.platform != "win32", reason="uses real Win32 window notifications")
def test_windows_notification_window_is_invisible_and_receives_only_targeted_messages():
    from ctypes import wintypes as w
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    send = user32.SendMessageW
    send.restype = ctypes.c_ssize_t
    send.argtypes = w.HWND, w.UINT, ctypes.c_size_t, ctypes.c_ssize_t
    user32.IsWindowVisible.argtypes = user32.IsWindow.argtypes = (w.HWND,)
    monitor = WindowsPowerMonitor()
    hwnd = monitor.hwnd
    try:
        assert user32.IsWindow(hwnd) and not user32.IsWindowVisible(hwnd)
        send(hwnd, WM_POWERBROADCAST, SUSPEND, 0)
        send(hwnd, WM_POWERBROADCAST, AUTOMATIC, 0)
        assert monitor.edge.take()
        send(hwnd, WM_POWERBROADCAST, USER, 0)
        assert not monitor.edge.take()
    finally:
        monitor.close()
    assert not user32.IsWindow(hwnd) and hwnd not in WindowsPowerMonitor._owners
    monitor.close()
