"""Cross-platform global-hotkey setup with explicit Linux session checks."""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Any

from utils.config_paths import get_logger


logger = get_logger(__name__)


class DesktopSessionError(RuntimeError):
    """Desktop automation cannot operate reliably in the current session."""


@dataclass(frozen=True)
class DesktopSessionStatus:
    supported: bool
    session_type: str
    detail: str


def get_desktop_session_status(
    *,
    environ: Mapping[str, str] | None = None,
    platform_name: str | None = None,
) -> DesktopSessionStatus:
    """Describe whether CtrlSpeak can use global hooks and injection here."""
    env = os.environ if environ is None else environ
    platform_value = (platform_name or sys.platform).lower()
    if platform_value.startswith("win"):
        return DesktopSessionStatus(True, "windows", "Windows desktop automation is available.")
    if not platform_value.startswith("linux"):
        return DesktopSessionStatus(
            False,
            platform_value,
            f"CtrlSpeak desktop automation is unsupported on {platform_value!r}.",
        )

    declared = str(env.get("XDG_SESSION_TYPE", "")).strip().lower()
    wayland_display = str(env.get("WAYLAND_DISPLAY", "")).strip()
    x_display = str(env.get("DISPLAY", "")).strip()
    if declared == "wayland" or (wayland_display and declared != "x11"):
        return DesktopSessionStatus(
            False,
            "wayland",
            "CtrlSpeak global hotkeys, active-field feedback, and text injection are not "
            "reliable in a native Wayland session. Log out, select the gear icon, choose "
            "Ubuntu on Xorg, then sign in again.",
        )
    if declared == "x11" and not x_display:
        return DesktopSessionStatus(
            False,
            "x11",
            "CtrlSpeak detected X11 but DISPLAY is unset. Start CtrlSpeak inside the signed-in "
            "desktop session instead of a headless shell or service.",
        )
    if x_display:
        return DesktopSessionStatus(
            True,
            "x11",
            "X11 global hotkeys and desktop automation are available.",
        )
    return DesktopSessionStatus(
        False,
        declared or "headless",
        "CtrlSpeak could not find an X11 DISPLAY. Run it inside an Ubuntu on Xorg desktop "
        "session; headless shells and services cannot provide the active-field workflow.",
    )


def ensure_desktop_automation_supported(
    *,
    environ: Mapping[str, str] | None = None,
    platform_name: str | None = None,
) -> DesktopSessionStatus:
    status = get_desktop_session_status(
        environ=environ,
        platform_name=platform_name,
    )
    if not status.supported:
        raise DesktopSessionError(status.detail)
    return status


def create_global_listener(
    *,
    on_press: Callable[[Any], None],
    on_release: Callable[[Any], None],
    environ: Mapping[str, str] | None = None,
    platform_name: str | None = None,
    listener_factory: Callable[..., Any] | None = None,
    command_edge=None,
) -> Any:
    """Observe dictation. Reserve only an explicitly armed Windows command key."""
    ensure_desktop_automation_supported(
        environ=environ,
        platform_name=platform_name,
    )
    if listener_factory is None:
        try:
            from pynput import keyboard
        except Exception as exc:
            raise DesktopSessionError(
                "CtrlSpeak could not initialise pynput for global hotkeys. Ensure the Python "
                "dependencies are installed and launch CtrlSpeak inside Ubuntu on Xorg. "
                f"{exc.__class__.__name__}: {exc}"
            ) from exc
        listener_factory = keyboard.Listener
    options = {}
    if (platform_name or sys.platform).lower().startswith("win"):
        # LLKHF_INJECTED: our own SendInput must never toggle shortcuts or
        # impersonate physical typing in the live editing guard.
        ctrl_vks = {0x11, 0xA2, 0xA3}
        alt_vks = {0x12, 0xA4, 0xA5}
        shift_vks = {0x10, 0xA0, 0xA1}
        held_mods = set()
        suppressed_space = None

        def physical(message, data):
            nonlocal suppressed_space
            if data.flags & 0x10:
                return False
            down = not (data.flags & 0x80)
            vk = data.vkCode
            if vk in ctrl_vks or vk in alt_vks or vk in shift_vks:
                if down:
                    held_mods.add(vk)
                else:
                    held_mods.discard(vk)
                return True
            if command_edge and vk in (0x77, 0x78, 0x79):
                if command_edge("f" + str(vk - 0x6f), down):
                    observer.suppress_event()
                    return False
            if command_edge and vk == 0x20:
                if not down and suppressed_space is not None:
                    chord, suppressed_space = suppressed_space, None
                    if command_edge(chord, False):
                        observer.suppress_event()
                        return False
                elif down:
                    has_ctrl = bool(held_mods & ctrl_vks)
                    has_alt = bool(held_mods & alt_vks)
                    has_shift = bool(held_mods & shift_vks)
                    if not has_ctrl and not has_alt and not has_shift and sys.platform == "win32":
                        try:
                            import ctypes
                            user32 = ctypes.windll.user32
                            has_ctrl = bool((user32.GetAsyncKeyState(0xA2) | user32.GetAsyncKeyState(0xA3)) & 0x8000)
                            has_alt = bool((user32.GetAsyncKeyState(0xA4) | user32.GetAsyncKeyState(0xA5)) & 0x8000)
                            has_shift = bool((user32.GetAsyncKeyState(0xA0) | user32.GetAsyncKeyState(0xA1)) & 0x8000)
                        except Exception:
                            pass
                    chord = None
                    if has_ctrl and not has_alt and not has_shift:
                        chord = "ctrl+space"
                    elif has_alt and not has_ctrl and not has_shift:
                        chord = "alt+space"
                    if chord and command_edge(chord, True):
                        suppressed_space = chord
                        observer.suppress_event()
                        return False
            return True
        options["win32_event_filter"] = physical
    observer = listener_factory(
        on_press=on_press,
        on_release=on_release,
        suppress=False,
        **options,
    )
    return observer


def key_name(key: Any) -> str:
    """Return stable pynput-style names without importing a platform backend."""
    char = getattr(key, "char", None)
    if isinstance(char, str):
        return char.lower()
    value = str(key).strip().lower()
    name = value[4:] if value.startswith("key.") else value
    # pynput can report the non-side-specific Key.ctrl (VK_CONTROL), rather
    # than Key.ctrl_l. Right Ctrl has its own explicit/extended representation.
    # Treat the generic left/default Control as the configured left key, not
    # as a third modifier that invalidates the two-Control Live chord.
    return "ctrl_l" if name == "ctrl" else name


def held_windows_shortcuts(primary: str, secondary: str) -> set[str]:
    """Only sample configured shortcut keys, never text or unrelated input."""
    import ctypes
    virtual = {"ctrl_r": 0xA3, "ctrl_l": 0xA2, "f8": 0x77, "f9": 0x78, "f10": 0x79}
    return {key for key in (primary, secondary)
            if ctypes.windll.user32.GetAsyncKeyState(virtual[key]) & 0x8000}


def retire_observer(observer, timeout: float = 1.0) -> bool:
    """Never replace a still-live hook, even when stop or join reports an error."""
    if observer is None:
        return True
    deadline = time.monotonic() + max(0., timeout)
    try:
        # pynput 1.8.1's Win32 stop() itself waits without a deadline for
        # MessageLoop.start(). Don't enter it if shutdown beat initialization.
        if type(observer).__module__.startswith(("pynput.keyboard._win32", "pynput.mouse._win32")):
            while observer.is_alive():
                loop = getattr(observer, "_message_loop", None)
                if loop is not None and loop._event.is_set():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(.01, remaining))
        if observer.is_alive():
            observer.stop()
            observer.join(timeout=max(0., deadline - time.monotonic()))
    except Exception:
        # pynput's join can re-raise the terminal exception from a dead hook.
        logger.warning("Input observer reported an error during retirement", exc_info=True)
    return not observer.is_alive()


def windows_hook_installed(observer, stop, timeout: float = 1.0) -> bool:
    """pynput 1.8.1 signals ready *before* SetWindowsHookExW and does not
    raise on a NULL hook. Inspect only this thread's installation receipt;
    no synthetic key, focus change, or unlimited Listener.wait().
    """
    from pynput._util.win32 import SystemHook
    deadline = time.monotonic() + timeout
    while observer.is_alive() and not stop.is_set():
        receipt = SystemHook._HOOKS.get(observer.ident)
        if receipt is not None and receipt._hook:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        stop.wait(min(remaining, .01))
    return False


def is_right_control(key: Any) -> bool:
    return key_name(key) == "ctrl_r"


def gesture_key_name(key: Any, *, platform_name: str | None = None) -> str:
    """Stable press/release identity, separate from translated feedback text.

    Windows pynput translates a printable key using the *current* modifiers on
    each event. Releasing Ctrl/Shift before the letter can therefore change its
    char (Ctrl+C's '\\x03' -> 'c', '!' -> '1'). Tracking that char strands a
    phantom held key and blocks subsequent gestures. Use VK identity for the
    recognizer only; feedback still receives the original key object.
    """
    name = key_name(key)
    if not (platform_name or sys.platform).startswith("win"):
        return name
    vk = getattr(key, "vk", None)
    if vk is None:
        vk = getattr(getattr(key, "value", None), "vk", None)
    if not isinstance(vk, int) or isinstance(vk, bool) or not 0 < vk <= 255:
        return name
    controls = {0x11: "ctrl_l", 0xA2: "ctrl_l", 0xA3: "ctrl_r",
                0x77: "f8", 0x78: "f9", 0x79: "f10", 0x1B: "esc"}
    return controls.get(vk, f"vk:{vk}")
