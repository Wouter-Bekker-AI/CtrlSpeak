"""Local adapters for Freefall actions. Never pass planner text to a shell."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from utils import command_desktop, desktop_windows, screen_vision, screen_windows as win
from utils.command_intents import Unavailable
from utils import screen_privacy as privacy
from utils.freefall.elements import parse_table
from utils.freefall.gate import diff_score, downscale, fit_size, thumbnail
from utils.freefall.observation import diff_box
from utils.freefall.open_links import instant_link, link_error
from utils.screen_context import interactive, reading_order
from utils.screen_targets import Hit
from utils.window_intents import Scope, WindowCommand

BROWSERS = {"chrome": "chrome.exe", "edge": "msedge.exe", "firefox": "firefox.exe",
            "brave": "brave.exe", "vivaldi": "vivaldi.exe", "opera": "opera.exe"}
APP_PATHS = {
    **BROWSERS,
    "word": "winword.exe",
    "microsoft word": "winword.exe",
    "excel": "excel.exe",
    "microsoft excel": "excel.exe",
    "powerpoint": "powerpnt.exe",
    "microsoft powerpoint": "powerpnt.exe",
    "vscode": "code.exe",
    "vs code": "code.exe",
    "visual studio code": "code.exe",
    "discord": "discord.exe",
    "spotify": "spotify.exe",
}
BUILTIN_APPS = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "task manager": "taskmgr.exe",
    "snipping tool": "snippingtool.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "windows powershell": "powershell.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "settings": "ms-settings:",
    "windows settings": "ms-settings:",
}
# Protect password managers and elevated system security tools while allowing
# ordinary developer tools (terminals, editors, IDEs).
BLOCKED = privacy.PROTECTED
MAX_FILL_CHARS = 2000


def clipboard_sequence():
    """Return the Windows clipboard sequence number without reading clipboard contents."""
    if sys.platform != "win32":
        return None
    try:
        return int(ctypes.windll.user32.GetClipboardSequenceNumber())
    except (AttributeError, OSError):
        return None


def _valid_type_text(text):
    return bool(text) and len(text) <= MAX_FILL_CHARS and all(ch.isprintable() or ch in "\n\t" for ch in text)
KEYS = {("return",): (13,), ("shift", "return"): (16, 13), ("option", "return"): (18, 13),
        ("tab",): (9,), ("shift", "tab"): (16, 9), ("option", "tab"): (18, 9),
        ("escape",): (27,), ("control", "escape"): (17, 27), ("cmd",): (91,), ("space",): (32,),
        ("delete",): (8,), ("forwarddelete",): (46,), ("f2",): (113,), ("f5",): (116,), ("f6",): (117,),
        ("up",): (38,), ("down",): (40,), ("left",): (37,), ("right",): (39,),
        ("pageup",): (33,), ("pagedown",): (34,), ("home",): (36,), ("end",): (35,),
        ("shift", "home"): (16, 36), ("shift", "end"): (16, 35),
        ("control", "home"): (17, 36), ("control", "end"): (17, 35),
        ("control", "a"): (17, 65), ("control", "c"): (17, 67), ("control", "shift", "c"): (17, 16, 67),
        ("control", "v"): (17, 86), ("control", "shift", "v"): (17, 16, 86), ("control", "x"): (17, 88),
        ("control", "z"): (17, 90), ("control", "y"): (17, 89), ("control", "shift", "z"): (17, 16, 90),
        ("control", "f"): (17, 70), ("control", "h"): (17, 72), ("control", "l"): (17, 76),
        ("control", "p"): (17, 80), ("control", "shift", "p"): (17, 16, 80),
        ("control", "t"): (17, 84), ("control", "w"): (17, 87), ("control", "shift", "t"): (17, 16, 84),
        ("control", "s"): (17, 83), ("control", "shift", "s"): (17, 16, 83), ("control", "n"): (17, 78),
        ("control", "shift", "n"): (17, 16, 78), ("control", "tab"): (17, 9),
        ("control", "shift", "tab"): (17, 16, 9), ("control", "+"): (17, 187),
        ("control", "="): (17, 187), ("control", "-"): (17, 189), ("control", "0"): (17, 48),
        ("option", "d"): (18, 68), ("option", "n"): (18, 78), ("option", "s"): (18, 83),
        ("option", "left"): (18, 37), ("option", "right"): (18, 39),
        ("k",): (75,), ("/",): (191,)}

_MODIFIER_VKS = {
    "control": 0x11,
    "rightcontrol": 0x11,
    "shift": 0x10,
    "rightshift": 0x10,
    "option": 0x12,
    "rightoption": 0x12,
    "cmd": 0x5B,
    "rightcmd": 0x5C,
}
_MODIFIER_CANON = {
    "control": "control",
    "rightcontrol": "control",
    "shift": "shift",
    "rightshift": "shift",
    "option": "option",
    "rightoption": "option",
    "cmd": "cmd",
    "rightcmd": "cmd",
}
_PRIMARY_VKS = {
    **{chr(c): ord(chr(c).upper()) for c in range(ord("a"), ord("z") + 1)},
    **{str(d): 0x30 + d for d in range(10)},
    **{f"f{n}": 0x70 + n - 1 for n in range(1, 13)},
    "return": 0x0D,
    "tab": 0x09,
    "space": 0x20,
    "escape": 0x1B,
    "delete": 0x08,
    "forwarddelete": 0x2E,
    "insert": 0x2D,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "capslock": 0x14,
    "volumeup": 0xAF,
    "volumedown": 0xAE,
    "mute": 0xAD,
    "-": 0xBD,
    "=": 0xBB,
    "+": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
}


def resolve_keys(combo):
    """Resolve any safe general Freefall key combo to Windows virtual key codes."""
    if not combo:
        return None
    normalized_combo = tuple(str(k).strip().lower() for k in combo)
    if normalized_combo in KEYS:
        return KEYS[normalized_combo]
    if normalized_combo in (("cmd",), ("rightcmd",)):
        return (_MODIFIER_VKS[normalized_combo[0]],)
    mods = normalized_combo[:-1]
    primary = normalized_combo[-1]
    if len(mods) > 3 or primary not in _PRIMARY_VKS:
        return None
    seen_mods = set()
    vks = []
    for mod in mods:
        if mod not in _MODIFIER_VKS:
            return None
        canon = _MODIFIER_CANON[mod]
        if canon in seen_mods:
            return None
        seen_mods.add(canon)
        vks.append(_MODIFIER_VKS[mod])
    # Hard-block dangerous OS-level shortcuts regardless of modifier order.
    if {"control", "option"} <= seen_mods and primary in ("delete", "forwarddelete"):
        return None
    if seen_mods == {"cmd"} and primary in ("l", "r", "x"):
        return None
    if seen_mods == {"control", "shift"} and primary == "escape":
        return None
    if {"control", "option"} <= seen_mods and primary in {f"f{n}" for n in range(1, 13)}:
        return None
    vks.append(_PRIMARY_VKS[primary])
    return tuple(vks)
_FAST_PASTE_APPS = frozenset({"Notepad", "Visual Studio Code", "Word", "Chrome", "Edge", "Firefox", "Brave"})
_START_APPS_LOCK = threading.Lock()
_START_APPS_CACHE: list[dict] | None = None

SPECULATIVE_TTL_S = 2.5
_PREFETCH_LOCK = threading.Lock()
_PREFETCH_STATE: dict | None = None
_PREFETCH_INFLIGHT = False
_PREFETCH_GENERATION = 0
_ORIG_INVENTORY = desktop_windows.inventory
_ORIG_CAPTURE_DESKTOP = screen_vision.capture_desktop

_CORROBORATE_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "as", "into",
    "and", "or", "but", "now", "has", "have", "had", "that", "this", "it", "its",
    "both", "shows", "showing", "shown", "contains", "containing", "contained",
    "displays", "displaying", "displayed", "visible", "verified", "matching",
    "matches", "matched", "successfully", "currently",
})
# Neutral action/layout narration words used when models paraphrase completion
# evidence (e.g. "Clicked Item 26 Billing Alerts in right detail pane"). Never
# enough on their own, and never includes state claims like fullscreen/archived.
_CORROBORATE_FRAMING_WORDS = frozenset({
    "clicked", "click", "select", "opened",
    "scrolled", "scroll", "navigated", "typed", "entered", "filled", "found", "located",
    "switched", "moved",
    "appears", "appeared", "appear", "reads", "read", "says", "saying",
    "pane", "panel", "sidebar", "section", "banner", "header", "heading", "area",
    "right", "left", "top", "bottom", "main", "detail", "details", "content",
    "page", "screen", "window", "dialog", "tab", "list", "menu", "field", "box",
    "file", "folder", "item", "entry", "row", "button", "link", "text", "label",
})
_EXPLORER_APPS = frozenset({"explorer", "file explorer"})
_EXPLORER_HIDDEN_EXT_HINT = (
    'File Explorer is hiding file extensions: when renaming with F2 or Rename, '
    'type ONLY the base name WITHOUT the extension (e.g. "report_final", NOT "report_final.txt") '
    'to avoid double extensions (.txt.txt).'
)


def _explorer_hides_extensions() -> bool:
    """Return True when Windows File Explorer hides known file extensions (HideFileExt != 0)."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Explorer\Advanced",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "HideFileExt")
            return bool(int(val))
    except OSError:
        return True
    except Exception:
        return False


def _maybe_explorer_hint(app_name: str, controls: list[dict], goal: str) -> str:
    if str(app_name or "").casefold() not in _EXPLORER_APPS:
        return ""
    if _explorer_hides_extensions():
        return _EXPLORER_HIDDEN_EXT_HINT
    # Fallback for tests / non-Win32: inline Explorer rename edit without a dot while goal names an extension.
    if re.search(r"\b[\w-]+\.[a-z0-9]{2,5}\b", str(goal or ""), re.I):
        for el in controls or ():
            if el.get("role") == "edit" and el.get("focused") and el.get("label") and "." not in str(el["label"]):
                return _EXPLORER_HIDDEN_EXT_HINT
    return ""
_SINGLE_WORD_KNOWN_APPS = frozenset(
    name for name in (*BUILTIN_APPS.keys(), *APP_PATHS.keys()) if " " not in name and len(name) >= 4
)
_HARD_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)+"
    r"|[A-Za-z]+\d[A-Za-z0-9]*"
    r"|\d+[A-Za-z][A-Za-z0-9]*"
    r"|[-−+]?\d+(?:[.,]\d+)*"
    r")"
    r"(?![A-Za-z0-9])"
)


def _canonical_numeric_forms(token: str) -> set[str]:
    """Normalize locale decimal & thousands separators (e.g. '437,6' <-> '437.6')."""
    forms: set[str] = set()

    def _trim_decimal(val: str) -> str:
        if "." in val:
            whole, frac = val.split(".", 1)
            frac = frac.rstrip("0")
            return f"{whole}.{frac}" if frac else whole
        return val

    if "," in token and "." in token:
        if token.rfind(".") > token.rfind(","):
            # US/UK grouped decimal: 1,234.56 -> 1234.56
            forms.add(_trim_decimal(token.replace(",", "")))
        else:
            # EU grouped decimal: 1.234,56 -> 1234.56
            forms.add(_trim_decimal(token.replace(".", "").replace(",", ".")))
    elif "," in token:
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
            # Could be English thousands (1,000 -> 1000) or EU 3-decimal (1,250 -> 1.25).
            forms.add(token.replace(",", ""))
        if token.count(",") == 1:
            forms.add(_trim_decimal(token.replace(",", ".")))
    elif "." in token:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
            forms.add(token.replace(".", ""))
        if token.count(".") == 1:
            forms.add(_trim_decimal(token))
    else:
        forms.add(token)
    return forms


_EVIDENCE_TERMS = re.compile(_HARD_TOKEN_RE.pattern + r"|[^\W_]+")
_RESULT_QUALIFIERS = frozenset({
    "not", "never", "no", "without", "cannot", "unable", "failed", "failure",
    "unsuccessful", "scheduled", "queued", "planned", "will", "might", "would",
    "could", "should", "awaiting", "blocked", "denied", "unconfirmed",
})


def _result_rows(text):
    """Keep a qualifier in one numbered record from changing its neighbour."""
    for row in re.split(r"[\n;|]|[.!?]\s+", str(text or "")):
        if not row:
            continue
        # OCR sometimes merges adjacent records, e.g. "Order A-17 paid
        # Order A-18 awaiting payment". Split only on repeated field names.
        seen = set()
        start = 0
        for match in re.finditer(r"\b([^\W\d_]+)\s+#?(?=[\w/-]*\d)", row):
            name = match[1].casefold()
            if name in seen:
                yield row[start:match.start()]
                start = match.start()
                seen.clear()
            seen.add(name)
        yield row[start:]


def _result_terms(text: str, ignore: frozenset[str]):
    """Keep the order and multiplicity of values and words within a result."""
    for match in _EVIDENCE_TERMS.finditer(text.casefold()):
        token = match.group()
        if re.fullmatch(r"[-−+]?\d+(?:[.,]\d+)*", token):
            sign = "-" if token[0] in "-−" else ""
            yield {sign + value for value in _canonical_numeric_forms(token.lstrip("+-−"))}
        elif any(ch.isdigit() for ch in token):
            yield {token}  # An alphanumeric identifier is one indivisible value.
        else:
            for part in re.findall(r"[^\W_]+", token):
                if part not in ignore:
                    yield {part}


def _contains_result(row, wanted, ignore):
    """Require one contiguous phrase after removing only neutral narration."""
    visible = list(_result_terms(row, ignore))
    return any(
        all(term & visible[start + i] for i, term in enumerate(wanted))
        for start in range(len(visible) - len(wanted) + 1)
    )


def _inventory_for_observe(target):
    """Fetch (ordinary, elevated, displays) while honoring monkeypatched desktop_windows.inventory."""
    if desktop_windows.inventory is _ORIG_INVENTORY and hasattr(desktop_windows, "inventory_with_elevated"):
        return desktop_windows.inventory_with_elevated(target)
    ordinary, displays = desktop_windows.inventory(target)
    return ordinary, [], displays


def _clear_prefetched() -> None:
    """Invalidate both the current frame and any worker still taking a screenshot."""
    global _PREFETCH_STATE, _PREFETCH_GENERATION
    with _PREFETCH_LOCK:
        _PREFETCH_GENERATION += 1
        _PREFETCH_STATE = None


def _expire_prefetched(generation):
    global _PREFETCH_STATE
    with _PREFETCH_LOCK:
        if _PREFETCH_GENERATION == generation:
            _PREFETCH_STATE = None


def _display_key():
    return tuple((int(m["number"]), tuple(int(v) for v in m["rect"]))
                 for m in win.display_rects()
                 if isinstance(m, dict) and len(m.get("rect") or ()) == 4)


def _window_key(rows):
    # The Agent Bar may briefly be foreground during Ctrl+Space. A change
    # to an external app, tab title, elevation, monitor or dialog invalidates reuse.
    return tuple((r.target.hwnd, r.target.pid, r.target.app, r.title, r.minimized, r.display.number)
                 for r in rows if r.target.pid != os.getpid())


@dataclass(frozen=True)
class Pace:
    overview_edge: int
    glide_seconds: float
    local_glide_seconds: float


_PACES = {
    "quick": Pace(1600, .075, .14),
    "balanced": Pace(2048, .10, .24),
    "precise": Pace(2560, .26, .32),
}


def task_pace(commands):
    host = getattr(commands, "host", None)
    settings = getattr(host, "settings", None) or {}
    return _PACES.get(str(settings.get("task_pace", "")), _PACES["balanced"])


def overview_options(commands):
    edge = task_pace(commands).overview_edge
    return {"overview_edge": edge} if edge != 2048 else {}


def _overview(raw, edge):
    from PIL import Image
    # Never increase a small source image, never change its aspect ratio and
    # never scale the native image used for OCR, hit validation and inspection.
    if edge not in (1600, 2048, 2400, 2560):
        edge = 2048
    effective_edge = 2400 if (edge == 2048 and raw.height > 0 and (raw.width / raw.height) >= 2.6) else edge
    if effective_edge == 1600 and max(raw.size) > effective_edge:
        # Two-stage reduction for large multi-display frames. Leave the
        # native, masked buffer intact for inspections and pre-click checks.
        size = fit_size(raw.width, raw.height, effective_edge)
        return raw.resize(size, resample=Image.Resampling.BICUBIC, reducing_gap=1.25)
    return downscale(raw, effective_edge, resample=Image.Resampling.BICUBIC)


def prefetch_desktop(active_target=None, *, sync: bool = False, overview_edge=2048) -> bool:
    """Warm one short-lived frame and UIA tree locally. A cancelled worker cannot repopulate the cache."""
    global _PREFETCH_INFLIGHT, _PREFETCH_STATE, _PREFETCH_GENERATION
    if sys.platform != "win32" and screen_vision.capture_desktop is _ORIG_CAPTURE_DESKTOP:
        return False
    with _PREFETCH_LOCK:
        if _PREFETCH_INFLIGHT:
            return False
        now = time.monotonic()
        if _PREFETCH_STATE is not None and (now - _PREFETCH_STATE["captured_at"]) < 0.4:
            return False
        _PREFETCH_GENERATION += 1
        generation = _PREFETCH_GENERATION
        _PREFETCH_STATE = None
        _PREFETCH_INFLIGHT = True

    def _worker():
        global _PREFETCH_INFLIGHT, _PREFETCH_STATE
        try:
            fg = active_target if active_target is not None else command_desktop.foreground()
            if not fg or not win._default_input_desktop():
                return
            apps, elevated, _ = _inventory_for_observe(fg)
            if privacy.private_target(fg, [*apps, *elevated]):
                return
            displays = _display_key()
            if not displays:
                return
            all_rows = [*apps, *elevated]

            def _cap_and_scale():
                raw_img, box = screen_vision.capture_desktop(all_rows)
                scaled = _overview(raw_img, overview_edge)
                return raw_img, box, scaled

            def _prefetch_uia():
                try:
                    win.warm_reader()
                except Exception:
                    pass
                if fg.pid == os.getpid():
                    return None, (), None, False
                try:
                    box = win.bounds(fg)
                    rows = [h for h in win.elements(fg) if win.visible(fg, h.center)]
                    return (fg.hwnd, fg.pid), box, rows, False
                except win.ProtectedField:
                    return (fg.hwnd, fg.pid), (), None, True
                except Exception:
                    return None, (), None, False

            with ThreadPoolExecutor(max_workers=2) as pool:
                cap_future = pool.submit(_cap_and_scale)
                uia_future = pool.submit(_prefetch_uia)
                raw, dbox, img = cap_future.result()
                uia_fg, uia_box, uia_rows, uia_protected = uia_future.result()

            remaining = SPECULATIVE_TTL_S - (time.monotonic() - now)
            # The timer only holds a serial number. A consumed image is released
            # as soon as its last real owner finishes, independently of expiry.
            with _PREFETCH_LOCK:
                if generation != _PREFETCH_GENERATION or remaining <= 0:
                    return
                timer = threading.Timer(remaining, _expire_prefetched, args=(generation,))
                timer.daemon = True
                timer.start()
                _PREFETCH_STATE = dict(
                    captured_at=now,
                    fg=(fg.hwnd, fg.pid),
                    windows=(_window_key(apps), _window_key(elevated)),
                    raw=raw,
                    dbox=dbox,
                    img=img,
                    mon_rects=displays,
                    overview_edge=overview_edge,
                    uia_fg=uia_fg,
                    uia_box=uia_box,
                    uia_rows=uia_rows,
                    uia_protected=uia_protected,
                )
        except Exception:
            # Prefetch is optional. Failures always fall back to a fresh observation.
            return
        finally:
            with _PREFETCH_LOCK:
                _PREFETCH_INFLIGHT = False

    if sync:
        _worker()
        with _PREFETCH_LOCK:
            return _PREFETCH_STATE is not None
    try:
        threading.Thread(target=_worker, daemon=True, name="CtrlSpeakPrefetch").start()
        return True
    except RuntimeError:
        with _PREFETCH_LOCK:
            _PREFETCH_INFLIGHT = False
        return False


def consume_prefetched(target, *, ttl: float = SPECULATIVE_TTL_S, inventory=None) -> dict | None:
    """Consume once, only for the same desktop and identifiable foreground app."""
    global _PREFETCH_STATE, _PREFETCH_GENERATION
    with _PREFETCH_LOCK:
        _PREFETCH_GENERATION += 1
        state = _PREFETCH_STATE
        _PREFETCH_STATE = None
    if not state or not target or time.monotonic() - state["captured_at"] >= ttl:
        return None
    try:
        if not win._default_input_desktop() or _display_key() != state["mon_rects"]:
            return None
        apps, elevated, _ = inventory if inventory is not None else _inventory_for_observe(target)
        if state["windows"] != (_window_key(apps), _window_key(elevated)):
            return None
        if privacy.private_target(target, [*apps, *elevated]):
            return None
        if state["fg"] != (target.hwnd, target.pid):
            if state["fg"][1] != os.getpid() or not any(same(r.target, target) for r in apps):
                return None
    except (ValueError, KeyError, TypeError, OSError, Unavailable):
        return None
    return state


def same(a, b):
    return bool(a and b and (a.pid, a.hwnd) == (b.pid, b.hwnd))


def _crop_native(raw_image, raw_bounds, target_bounds):
    if raw_image is None or len(raw_bounds) != 4 or len(target_bounds) != 4:
        return None
    dl, dt, dr, db = raw_bounds
    tl, tt, tr, tb = target_bounds
    x1 = max(0, min(raw_image.width, tl - dl))
    y1 = max(0, min(raw_image.height, tt - dt))
    x2 = max(0, min(raw_image.width, tr - dl))
    y2 = max(0, min(raw_image.height, tb - dt))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return raw_image.crop((x1, y1, x2, y2))


@dataclass
class View:
    target: object
    bounds: tuple
    table: object
    hits: dict
    prompt: dict
    image: object
    windows: tuple
    scope: str = "window"
    raw_image: object = None
    raw_bounds: tuple = ()
    target_bounds: tuple = ()
    window_bounds: dict | None = None

    def comparison(self, other):
        """Reuse the same Freefall change measurement for completion and settling."""
        matching = (self.image is not None and other.image is not None
                    and self.image.size == other.image.size)
        delta = diff_box(self.image, other.image, threshold=18)[0] if matching else None
        return self.changed(other, desktop_delta=delta), delta

    def changed(self, other, *, desktop_delta=None):
        if not same(self.target, other.target) or self.prompt["controls"] != other.prompt["controls"]:
            return True
        if self.image is None or other.image is None:
            return False
        if self.image.size != other.image.size:
            return True
        desktop = self.scope == "desktop"
        threshold, limit = (18, .0004) if desktop else (24, .002)
        if desktop and desktop_delta is not None:
            if desktop_delta > limit:
                return True
        elif diff_box(self.image, other.image, threshold=threshold)[0] > limit:
            return True
        if desktop and self.target_bounds and self.target_bounds == other.target_bounds:
            crop_a = _crop_native(self.raw_image, self.raw_bounds, self.target_bounds)
            crop_b = _crop_native(other.raw_image, other.raw_bounds, other.target_bounds)
            if crop_a is not None and crop_b is not None and crop_a.size == crop_b.size:
                if diff_box(crop_a, crop_b, threshold=16)[0] > .0005:
                    return True
        return False

    def corroborates(self, evidence, *, verified_outcomes=(), focused=False, owner=None):
        """Require on-screen corroboration before reporting a result.

        Supports exact substring matches plus fail-closed multi-clause and
        locale-decimal matching (e.g. '437,6' <-> '437.6', '7842-K').
        """
        def words(text):
            normalized = re.sub(r"\b\w+n['’]t\b", "not", str(text or "").casefold())
            return " ".join(re.findall(r"[^\W_]+", normalized))

        needle = words(evidence)
        if not needle:
            return False

        # A total on a different display is not evidence for the current
        # action. Preserve the existing multi-app check for explicit comparisons.
        named_apps = set(needle.split()) & _SINGLE_WORD_KNOWN_APPS
        focused = focused and len(named_apps) < 2 and self.scope in ("desktop", "zoom")
        background = focused and owner is not None and (
            self.target is None or owner != (self.target.hwnd, self.target.pid))
        labels = list(verified_outcomes)
        if not background:
            labels.extend([self.prompt.get("app", ""), *self.prompt.get("local_ocr", [])])
            labels.extend(el["label"] for el in self.prompt["controls"]
                          if el["role"] != "tabitem" or el.get("selected_or_on") is not False)
        for row in self.prompt.get("open_windows") or ():
            if background or (focused and (not row.get("active") or row.get("minimized"))):
                continue
            app_name = str(row.get("app", ""))
            labels.append(app_name)
            labels.append(str(row.get("title", "")))
            if row.get("fullscreen"):
                labels.append(f"fullscreen full screen {app_name} screen {row.get('screen', '')}")
            if row.get("maximized"):
                labels.append(f"maximized {app_name} screen {row.get('screen', '')}")
        state = None if background else self.prompt.get("active_window_state")
        if state == "fullscreen":
            labels.append("fullscreen full screen")
        elif state == "maximized":
            labels.append("maximized")

        # Numbers and state must belong to the same result, not merely coexist
        # somewhere in the window. Preserve the original UIA/OCR row boundaries.
        def _matches_chunks(chunks):
            rows = [row for chunk in chunks for row in _result_rows(chunk)]
            all_row_words = set(words(" ".join(rows)).split())
            if not named_apps <= all_row_words:
                return False

            def matches(claim):
                # Ignore a trailing description of a code, never a separate state or value.
                if re.search(r"\d", claim):
                    claim = re.sub(r",\s*matching the verified (?:[a-z]+ ){0,4}(?:code|identifier)\.?$",
                                   "", claim, flags=re.I)
                plain = words(claim)
                if not plain:
                    return False
                tokens = set(plain.split())
                qualifiers = tokens & _RESULT_QUALIFIERS
                ignore = _CORROBORATE_STOPWORDS | _CORROBORATE_FRAMING_WORDS
                numbered = bool(re.search(r"\d", claim))
                if numbered:
                    ignore = ignore | named_apps
                    # "Row 108" still needs a row, even though "row" is often narration.
                    if not named_apps and not any(w.isalpha() for w in tokens - ignore):
                        ignore = _CORROBORATE_STOPWORDS
                wanted = list(_result_terms(claim, ignore))
                for row in rows:
                    label = words(row)
                    if (set(label.split()) & _RESULT_QUALIFIERS) != qualifiers:
                        continue
                    if not numbered and " " + plain + " " in " " + label + " ":
                        return True
                    if wanted and (numbered or len(wanted) >= 2) and _contains_result(row, wanted, ignore):
                        return True
                # Fail-closed support for a verbatim quoted screen label plus neutral
                # location/context narration (e.g. '"Wikipedia The Free Encyclopedia"
                # is visible in the selected Wikipedia tab.'), requiring zero outer
                # qualifiers, zero outer digits, and every remaining outer word on screen.
                _loc_containers = frozenset({"tab", "window", "pane", "panel", "page", "screen"})
                _loc_modifiers = frozenset({"selected", "active", "current", "new", "open", "loaded", "browser"})
                quoted_spans = re.findall(r'"([^"\r\n]{2,})"', claim)
                if len(quoted_spans) == 1:
                    quoted = quoted_spans[0].strip()
                    outer = claim.replace(f'"{quoted_spans[0]}"', " ")
                    outer_tokens = set(words(outer).split())
                    outer_ignore = (ignore | _loc_modifiers) if (outer_tokens & _loc_containers) else ignore
                    if (
                        quoted
                        and quoted != claim.strip()
                        and not (outer_tokens & _RESULT_QUALIFIERS)
                        and not re.search(r"\d", outer)
                        and (outer_tokens - outer_ignore) <= all_row_words
                        and matches(quoted)
                    ):
                        return True
                # Same fail-closed check for an unquoted trailing location clause
                # ("... is visible in the selected Wikipedia tab.").
                loc_match = re.search(
                    r"\s+(?:is\s+|are\s+)?(?:now\s+)?(?:visible\s+|shown\s+|displayed\s+|loaded\s+|open(?:ed)?\s+)?"
                    r"(?:in|on)\s+(?:the\s+)?(?:active\s+|current\s+|selected\s+|new\s+|opened\s+)?"
                    r"[^.!?;,\r\n]{1,40}?\b(?:tab|window|pane|panel|page|screen)\.?$",
                    claim,
                    re.I,
                )
                if loc_match:
                    head = claim[:loc_match.start()].strip()
                    tail = loc_match.group(0)
                    tail_tokens = set(words(tail).split())
                    if (
                        head
                        and not (tail_tokens & _RESULT_QUALIFIERS)
                        and not re.search(r"\d", tail)
                        and (tail_tokens - (ignore | _loc_modifiers)) <= all_row_words
                        and matches(head)
                    ):
                        return True
                return False

            # Independent, numbered claims may describe two separate results.
            clauses = re.split(r";|,?\s+and\s+", evidence, flags=re.I)
            if len(clauses) > 1 and all(re.search(r"\d", part) for part in clauses):
                return all(matches(part) for part in clauses)
            return matches(evidence)

        if _matches_chunks(labels):
            return True
        if self.image is not None and self.prompt.get("image_size"):
            ocr_targets = []
            if self.scope == "desktop" or focused:
                rect = (self.window_bounds or {}).get(owner, ()) if background else self.target_bounds
                native = _crop_native(self.raw_image, self.raw_bounds, rect)
                if native is not None:
                    ocr_targets.append(native)
            if not focused and ("local_ocr" not in self.prompt or not ocr_targets):
                ocr_targets.append(self.image)
            accumulated = list(labels)
            for candidate in ocr_targets:
                try:
                    ocr_lines = [" ".join(w["text"] for w in line) for line in screen_vision.read_text(candidate)]
                    accumulated.extend(ocr_lines)
                    if _matches_chunks(accumulated):
                        return True
                except Unavailable:
                    pass
        return False

    def _same_window_and_bounds(self, px, py):
        owner = win.window_at((px, py))
        if not owner:
            return False
        hwnd, pid, app_name, title = owner
        if BLOCKED.search(app_name) or BLOCKED.search(title):
            return False
        if self.window_bounds:
            prior_box = self.window_bounds.get((hwnd, pid))
            if prior_box is None:
                return False
            try:
                now_box = win.bounds(command_desktop.Target(hwnd, pid, 0, app_name))
            except Unavailable:
                return False
            return now_box == prior_box
        return bool(self.target and (hwnd, pid) == (self.target.hwnd, self.target.pid))

    def check_pixels(self, *points, allow_lively=False):
        """Compare each intended contact point with the frame the planner saw."""
        if not self.prompt.get("image_size") or self.image is None:
            raise win.StaleTarget("The visual target changed.")
        phys = [self.pixel(x, y) for x, y in points]
        if self.scope == "window":
            if win.bounds(self.target) != self.bounds:
                raise win.StaleTarget("The visual target changed.")
            current = downscale(screen_vision.capture(self.bounds), 1440)
            if current.size != self.image.size:
                raise win.StaleTarget("Window size changed.")
            for x, y in points:
                box = (max(0, x-16), max(0, y-16), min(self.image.width, x+16), min(self.image.height, y+16))
                if diff_score(thumbnail(self.image.crop(box)), thumbnail(current.crop(box))) > 4:
                    raise win.StaleTarget("The visual target changed.")
            return
        # Fast patch-only capture against native raw_image crop (<3 ms vs 183 ms full-desktop).
        if self.raw_image is not None and len(self.raw_bounds) == 4:
            dl, dt, dr, db = self.raw_bounds
            for px, py in phys:
                pbox = (max(dl, px - 36), max(dt, py - 36), min(dr, px + 36), min(db, py + 36))
                if pbox[2] - pbox[0] < 4 or pbox[3] - pbox[1] < 4:
                    continue
                before = self.raw_image.crop((pbox[0] - dl, pbox[1] - dt, pbox[2] - dl, pbox[3] - dt))
                after = screen_vision.capture(pbox)
                if after.size != before.size:
                    raise win.StaleTarget("Window size changed.")
                if diff_score(thumbnail(before), thumbnail(after)) > 18:
                    # Distinguish continuously animating media (video/stream/canvas)
                    # from a static popup or window replacement (OpenSky guard pattern).
                    if allow_lively and self._same_window_and_bounds(px, py):
                        t0 = thumbnail(after)
                        time.sleep(.075)
                        live1 = screen_vision.capture(pbox)
                        if live1.size == before.size:
                            t1 = thumbnail(live1)
                            time.sleep(.075)
                            live2 = screen_vision.capture(pbox)
                            if live2.size == before.size:
                                t2 = thumbnail(live2)
                                if diff_score(t0, t1) > 3.0 and diff_score(t1, t2) > 3.0:
                                    continue
                    raise win.StaleTarget("The visual target changed.")
            return
        current = screen_vision.capture(self.bounds)
        if current.size != self.image.size:
            current = downscale(current, max(self.image.size))
        if current.size != self.image.size:
            raise win.StaleTarget("Window size changed.")
        for x, y in points:
            box = (max(0, x-16), max(0, y-16), min(self.image.width, x+16), min(self.image.height, y+16))
            if diff_score(thumbnail(self.image.crop(box)), thumbnail(current.crop(box))) > 18:
                raise win.StaleTarget("The visual target changed.")

    def pixel(self, x, y):
        if not self.prompt.get("image_size") or self.image is None:
            raise Unavailable("A visual point needs a current image.")
        l, t, r, b = self.bounds
        if not (0 <= x < self.image.width and 0 <= y < self.image.height):
            raise Unavailable("Point outside the image.")
        px = l + int((x+.5)*(r-l)/self.image.width)
        py = t + int((y+.5)*(b-t)/self.image.height)
        if self.scope in ("desktop", "zoom") and not win.point_on_monitor(px, py):
            raise Unavailable("Point is in an empty area outside your monitors.")
        return px, py

    def desktop_rect(self, x, y, w, h):
        """Convert an image-space box (x, y, w, h) into physical desktop bounds (l, t, r, b)."""
        if not self.prompt.get("image_size") or self.image is None:
            raise Unavailable("Zoom requires a current image.")
        l, t, r, b = self.bounds
        sx = (r - l) / self.image.width
        sy = (b - t) / self.image.height
        dl = l + int(max(0, x) * sx)
        dt = t + int(max(0, y) * sy)
        dr = l + int(min(self.image.width, x + max(1, w)) * sx)
        db = t + int(min(self.image.height, y + max(1, h)) * sy)
        if dr <= dl or db <= dt:
            raise Unavailable("Zoom region is empty.")
        return dl, dt, dr, db


def table_for(sequence, box, rows, goal):
    l, t, r, b = box
    words = set(re.findall(r"\w{3,}", goal.casefold()))
    def priority(h):
        relevant = bool(words.intersection(re.findall(r"\w+", h.name.casefold())))
        return (not bool(h.layer), not h.focused, not relevant, not interactive(h), reading_order(h))
    hits, records = {}, []
    for hit in sorted(rows, key=priority):
        x, y, width, height = hit.rect
        if not (l <= hit.center[0] < r and t <= hit.center[1] < b):
            continue
        # Keep provider context separate from raw values, paths and native identities.
        if hit.role in ("edit", "document", "combobox") and hit.raw_name is None:
            name = hit.help or hit.role
        else:
            name = hit.name if hit.raw_name != "" or hit.help else hit.role
        n = len(hits)+1
        hits[n] = hit
        records.append(dict(n=n, role=hit.role, title=name[:80], x=x-l, y=y-t, w=width, h=height,
                            layer=hit.layer, ancestor=hit.parent.split(" / ")[-1][:40]))
        if n == 150:
            break
    table = parse_table(dict(table=str(sequence), frame_seq=sequence, frame=[r-l, b-t], elements=records))
    lines = []
    for n in table.elements:
        el, hit = table.get(n), hits[n]
        item = dict(id=n, role=hit.role, label=el.get("title", ""))
        item["center_percent"] = [round(100*(hit.center[0]-l)/(r-l)), round(100*(hit.center[1]-t)/(b-t))]
        if hit.focused:
            item["focused"] = True
        if el.get("ancestor"):
            item["group"] = el["ancestor"]
        if hit.state is not None:
            item["selected_or_on"] = hit.state
        if hit.layer:
            item["layer"] = hit.layer
        if hit.actions:
            item["actions"] = hit.actions
        lines.append(item)
    return table, hits, lines


def _monitor_metadata(desktop_box):
    dl, dt, dr, db = desktop_box
    dw, dh = max(1, dr - dl), max(1, db - dt)
    monitors = []
    for item in win.display_rects():
        ml, mt, mr, mb = item["rect"]
        monitors.append(dict(
            number=item["number"],
            primary=item["primary"],
            rect=item["rect"],
            grid=[
                round(1000 * (ml - dl) / dw),
                round(1000 * (mt - dt) / dh),
                round(1000 * (mr - dl) / dw),
                round(1000 * (mb - dt) / dh),
            ],
        ))
    return monitors


def _grid_rect(box, view_box):
    vl, vt, vr, vb = view_box
    vw, vh = max(1, vr - vl), max(1, vb - vt)
    return [
        max(0, min(1000, round(1000 * (box[0] - vl) / vw))),
        max(0, min(1000, round(1000 * (box[1] - vt) / vh))),
        max(0, min(1000, round(1000 * (box[2] - vl) / vw))),
        max(0, min(1000, round(1000 * (box[3] - vt) / vh))),
    ]


def _is_zoomed(hwnd):
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.IsZoomed(int(hwnd)))
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def _covers_monitor(box, monitors):
    if not box or len(box) != 4 or not monitors:
        return False
    l, t, r, b = box
    w_area = max(0, r - l) * max(0, b - t)
    if w_area <= 0:
        return False
    for mon in monitors:
        rect = mon.get("rect")
        if not rect or len(rect) != 4:
            continue
        ml, mt, mr, mb = rect
        m_area = max(1, (mr - ml) * (mb - mt))
        ix = max(0, min(r, mr) - max(l, ml))
        iy = max(0, min(b, mb) - max(t, mt))
        if (ix * iy) / m_area >= 0.98:
            return True
    return False


def _window_summary(apps, target, view_box=None, *, monitors=None, bounds_out=None):
    rows = []
    for row in apps[:24]:
        app = row.target.app
        if privacy.protected(app, row.title):
            continue
        title = row.title[:80]
        entry = dict(
            app=app,
            title=title,
            screen=row.display.number,
            minimized=row.minimized,
            active=same(row.target, target),
        )
        if view_box and not row.minimized and not BLOCKED.search(app):
            try:
                box = win.bounds(row.target)
                entry["grid"] = _grid_rect(box, view_box)
                entry["maximized"] = _is_zoomed(row.target.hwnd)
                entry["fullscreen"] = _covers_monitor(box, monitors or ())
                if bounds_out is not None:
                    bounds_out[(row.target.hwnd, row.target.pid)] = box
            except Unavailable:
                pass
        rows.append(entry)
    return rows


def _elevated_summary(elevated, view_box=None):
    rows = []
    for row in elevated[:12]:
        app = row.target.app
        if privacy.protected(app, row.title):
            continue
        title = row.title[:80]
        entry = dict(
            app=app,
            title=title,
            screen=row.display.number,
            minimized=row.minimized,
            elevated=True,
        )
        if view_box and not row.minimized and not BLOCKED.search(app):
            try:
                entry["grid"] = _grid_rect(win.bounds(row.target), view_box)
            except Unavailable:
                pass
        rows.append(entry)
    return rows


_OCR_AUTO_APPS = frozenset({
    "chrome", "edge", "firefox", "brave", "vivaldi", "opera",
    "electron", "spotify", "discord", "code", "vscode", "obs", "figma",
})
_ORIG_READ_TEXT = screen_vision.read_text


def _spatial_ocr_elements(ocr_lines, image_size, uia_lines, *, limit: int = 48) -> list[dict]:
    """Build compact scrubbed spatial OCR items deduplicated against interactive UIA controls."""
    from utils.screen_privacy import scrub

    iw = max(1, int(image_size[0])) if image_size and len(image_size) == 2 else 1
    ih = max(1, int(image_size[1])) if image_size and len(image_size) == 2 else 1
    uia_labels = {
        " ".join(str(item.get("label") or "").casefold().split())
        for item in (uia_lines or ())
        if isinstance(item, dict) and item.get("label")
    }
    elements: list[dict] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for line in ocr_lines or ():
        if not isinstance(line, (list, tuple)) or not line:
            continue
        words = [w for w in line if isinstance(w, dict) and str(w.get("text") or "").strip()]
        if not words:
            continue
        raw_text = " ".join(str(w.get("text") or "").strip() for w in words)
        clean_text = scrub(" ".join(raw_text.split()))[:80]
        if not clean_text:
            continue
        norm_text = clean_text.casefold()
        if norm_text in uia_labels:
            continue
        rects = [
            w.get("rect") for w in words
            if isinstance(w.get("rect"), (list, tuple)) and len(w.get("rect")) == 4
        ]
        if not rects:
            continue
        x1 = min(int(r[0]) for r in rects)
        y1 = min(int(r[1]) for r in rects)
        x2 = max(int(r[0]) + max(1, int(r[2])) for r in rects)
        y2 = max(int(r[1]) + max(1, int(r[3])) for r in rects)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        cx_pct = max(0, min(100, round(100.0 * (x1 + bw / 2.0) / iw)))
        cy_pct = max(0, min(100, round(100.0 * (y1 + bh / 2.0) / ih)))
        dedup_key = (norm_text, cx_pct // 4, cy_pct // 4)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        elements.append({
            "text": clean_text,
            "center_percent": [cx_pct, cy_pct],
            "rect_percent": [
                max(0, min(100, round(100.0 * x1 / iw))),
                max(0, min(100, round(100.0 * y1 / ih))),
                max(1, min(100, round(100.0 * bw / iw))),
                max(1, min(100, round(100.0 * bh / ih))),
            ],
        })
        if len(elements) >= limit:
            break
    return elements


def observe(sequence, target, goal, share_image, valid, *, ocr=False, full_desktop=False,
            zoom_box=None, use_prefetch=False, overview_edge=2048):
    if not valid():
        raise Unavailable("Task interrupted.")
    if not win._default_input_desktop():
        raise Unavailable("Switch back to the ordinary Windows desktop first.")
    inventory = _inventory_for_observe(target)
    apps, elevated, _ = inventory
    prefetched = (consume_prefetched(target, inventory=inventory)
                  if full_desktop and use_prefetch and zoom_box is None else None)
    all_rows = [*apps, *elevated]
    private = privacy.private_target(target, all_rows)
    names = list(dict.fromkeys(row.target.app for row in apps
                              if not privacy.protected(row.target.app, row.title)))[:36]
    if full_desktop:
        def _capture_and_scale():
            if prefetched is not None:
                img = prefetched["img"]
                if prefetched.get("overview_edge", 2048) != overview_edge:
                    img = _overview(prefetched["raw"], overview_edge)
                return prefetched["raw"], prefetched["dbox"], img, prefetched["dbox"], "desktop"
            raw, dbox = screen_vision.capture_desktop([*apps, *elevated])
            if zoom_box:
                is_monitor = (zoom_box[2] - zoom_box[0]) >= 1200 and (zoom_box[3] - zoom_box[1]) >= 700
                img, vbox = screen_vision.crop_zoom(raw, dbox, zoom_box, max_dim=1920 if is_monitor else 1280)
                return raw, dbox, img, vbox, "zoom"
            img = _overview(raw, overview_edge)
            return raw, dbox, img, dbox, "desktop"

        def _read_uia():
            if private:
                return "", (), None
            try:
                box = win.bounds(target)
                rows = [h for h in win.elements(target) if win.visible(target, h.center)]
                return target.app, box, rows
            except win.ProtectedField:
                raise
            except Unavailable:
                return target.app, (), None

        if prefetched is not None:
            raw_image, desktop_box, image, view_box, scope = _capture_and_scale()
            if prefetched.get("uia_protected") and prefetched.get("uia_fg") == (target.hwnd, target.pid):
                raise win.ProtectedField("Leave the protected field and try again.")
            cached_rows = prefetched.get("uia_rows")
            cached_box = prefetched.get("uia_box")
            can_reuse_uia = False
            if (
                not private
                and cached_rows is not None
                and cached_box
                and prefetched.get("uia_fg") == (target.hwnd, target.pid)
            ):
                try:
                    live_box = win.bounds(target)
                    if live_box == cached_box:
                        active_app, target_bounds, uia_rows = target.app, live_box, cached_rows
                        can_reuse_uia = True
                except Exception:
                    can_reuse_uia = False
            if not can_reuse_uia:
                active_app, target_bounds, uia_rows = _read_uia()
        else:
            # Hide capture + resize latency behind the active-window UIA scan.
            with ThreadPoolExecutor(max_workers=2) as pool:
                cap_future = pool.submit(_capture_and_scale)
                uia_future = pool.submit(_read_uia)
                raw_image, desktop_box, image, view_box, scope = cap_future.result()
                active_app, target_bounds, uia_rows = uia_future.result()

        lines, hits = [], {}
        if uia_rows is not None and target_bounds:
            table, hits, lines = table_for(sequence, target_bounds, uia_rows, goal)
        else:
            table, _, _ = table_for(sequence, desktop_box, [], goal)
        if not valid():
            raise Unavailable("Task interrupted.")
        vl, vt, vr, vb = view_box
        vw, vh = max(1, vr - vl), max(1, vb - vt)
        for item in lines:
            hit = hits.get(item["id"])
            if hit:
                cx, cy = hit.center
                if vl <= cx < vr and vt <= cy < vb:
                    item["grid"] = [round(1000 * (cx - vl) / vw), round(1000 * (cy - vt) / vh)]
        monitors = _monitor_metadata(desktop_box)
        window_bounds = {}
        open_windows = _window_summary(apps, target, view_box=desktop_box, monitors=monitors, bounds_out=window_bounds)
        active_row = next((r for r in open_windows if r.get("active")), None)
        active_state = (
            "fullscreen" if active_row and active_row.get("fullscreen")
            else "maximized" if active_row and active_row.get("maximized")
            else "normal"
        )
        prompt = dict(
            app=active_app,
            active_window_state=active_state,
            open_apps=names,
            open_windows=open_windows,
            monitors=monitors,
            controls=lines,
            image_size=list(image.size),
            zoomed=(scope == "zoom"),
        )
        if elevated:
            prompt["elevated_windows"] = _elevated_summary(elevated, view_box=desktop_box)
        explorer_hint = _maybe_explorer_hint(active_app, lines, goal)
        if explorer_hint:
            prompt["explorer_hint"] = explorer_hint
        if scope == "zoom":
            prompt["zoom_box"] = list(view_box)
        if ocr:
            ocr_img = _crop_native(raw_image, desktop_box, target_bounds) if scope == "desktop" else None
            try:
                text = screen_vision.read_text(ocr_img or image)
                # Keep the most recent lines when output exceeds 64 lines (e.g. PowerShell bottom output).
                tail = text[-64:] if len(text) > 64 else text
                prompt["local_ocr"] = [" ".join(w["text"] for w in line)[:128] for line in tail]
            except Unavailable:
                pass
        return View(target, view_box, table, hits, prompt, image, tuple(apps),
                    scope=scope, raw_image=raw_image, raw_bounds=desktop_box, target_bounds=target_bounds,
                    window_bounds=window_bounds)

    if private:
        table, _, _ = table_for(sequence, (0, 0, 1, 1), [], goal)
        return View(target, (), table, {}, dict(app="", open_apps=names, controls=[]), None, tuple(apps))
    box = win.bounds(target)
    try:
        rows = win.elements(target)
    except win.ReadFailed:
        rows = []
    rows = [h for h in rows if win.visible(target, h.center)]
    if not valid() or not same(command_desktop.foreground(), target):
        raise Unavailable("Window changed during inspection.")
    table, hits, lines = table_for(sequence, box, rows, goal)
    monitors_meta = []
    try:
        monitors_meta = [
            {"number": int(m["number"]), "primary": bool(m.get("primary"))}
            for m in (win.display_rects() or ())
            if isinstance(m, dict) and m.get("number") is not None
        ]
    except Exception:
        monitors_meta = []
    open_windows = _window_summary(apps, target)
    active_row = next((r for r in open_windows if r.get("active")), None)
    active_state = (
        "fullscreen" if active_row and active_row.get("fullscreen")
        else "maximized" if active_row and active_row.get("maximized")
        else ("maximized" if _is_zoomed(target.hwnd) else "normal")
    )
    prompt = dict(
        app=target.app,
        active_window_state=active_state,
        open_apps=names,
        open_windows=open_windows,
        controls=lines,
    )
    if monitors_meta:
        prompt["monitors"] = monitors_meta
    if elevated:
        prompt["elevated_windows"] = _elevated_summary(elevated)
    explorer_hint = _maybe_explorer_hint(target.app, lines, goal)
    if explorer_hint:
        prompt["explorer_hint"] = explorer_hint
    try:
        captured = screen_vision.capture_masked(box, all_rows)
        image = downscale(captured, 1440)
    except OSError:
        image = None
    if image and share_image:
        prompt["image_size"] = list(image.size)
    wants_auto_ocr = (
        ocr
        or not lines
        or len(lines) <= 10
        or (target.app or "").strip().casefold() in _OCR_AUTO_APPS
    )
    can_run_ocr = ocr or not lines or (sys.platform == "win32") or (screen_vision.read_text is not _ORIG_READ_TEXT)
    if image and wants_auto_ocr and can_run_ocr:
        try:
            text = screen_vision.read_text(image)
            prompt["local_ocr"] = [" ".join(w["text"] for w in line)[:128] for line in text[:36]]
            ocr_elems = _spatial_ocr_elements(text, image.size, lines, limit=48)
            if ocr_elems:
                prompt["ocr_elements"] = ocr_elems
        except Unavailable:
            pass
    return View(target, box, table, hits, prompt, image, tuple(apps),
                window_bounds={(target.hwnd, target.pid): box})


def _app_exe(app, table=APP_PATHS):
    if sys.platform != "win32":
        return None
    import winreg
    name = table.get(app.casefold())
    if not name:
        return None
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = "Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\" + name
            path = Path(winreg.QueryValue(root, key).strip('"'))
            if path.is_absolute() and path.name.casefold() == name and path.is_file():
                return str(path)
        except OSError:
            pass
    return None


def _browser_exe(app):
    return _app_exe(app, BROWSERS)


def _start_apps_list():
    global _START_APPS_CACHE
    with _START_APPS_LOCK:
        if _START_APPS_CACHE is not None:
            return _START_APPS_CACHE
    shell = Path(os.environ.get("SystemRoot", "")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = ("[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
              "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress")
    try:
        proc = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
                              timeout=8, capture_output=True, check=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        rows = json.loads(proc.stdout.decode("utf-8-sig"))
    except (ValueError, OSError, subprocess.SubprocessError):
        raise Unavailable("Windows could not read the Start menu.") from None
    if isinstance(rows, dict):
        rows = [rows]
    clean = [
        {"Name": str(r.get("Name") or ""), "AppID": str(r.get("AppID") or "")}
        for r in rows if isinstance(r, dict) and r.get("Name") and r.get("AppID")
    ]
    with _START_APPS_LOCK:
        _START_APPS_CACHE = clean
    return clean


def _installed(name, valid):
    """Resolve a Windows Start menu app name (exact, then unambiguous prefix/token) to its AppID."""
    rows = _start_apps_list()
    aliases = {
        "chrome": "google chrome",
        "edge": "microsoft edge",
        "firefox": "mozilla firefox",
        "vscode": "visual studio code",
        "vs code": "visual studio code",
        "code": "visual studio code",
    }
    wanted = {name, aliases.get(name, name)}
    matches = {r["AppID"] for r in rows if r["Name"].casefold() in wanted}
    if not matches:
        # Unambiguous prefix fallback (e.g. "WordPad" or "Visual Studio Code")
        matches = {
            r["AppID"] for r in rows
            if any(r["Name"].casefold().startswith(w + " ") or r["Name"].casefold().startswith(w) for w in wanted)
        }
    if not matches:
        # Unambiguous whole-word token fallback
        query_tokens = set(re.findall(r"\w+", name))
        if query_tokens:
            matches = {
                r["AppID"] for r in rows
                if query_tokens <= set(re.findall(r"\w+", r["Name"].casefold()))
            }
    if len(matches) != 1 or not valid():
        raise Unavailable("No unique installed app. Use its Windows Start menu name.")
    return matches.pop()


def link(name):
    address = instant_link(name)
    if address:
        if (link_error(address) or urlsplit(address).scheme != "https" or not urlsplit(address).hostname
                or urlsplit(address).port not in (None, 443)):
            raise Unavailable("Use a standard HTTPS website.")
    return address


def _choose_matching_window(rows, target, query):
    """Deterministically select the best matching window when multiple windows of one app exist."""
    if len(rows) == 1:
        return rows[0]
    needle = query.casefold().strip()
    title_hits = [r for r in rows if needle and needle in r.title.casefold()]
    if len(title_hits) == 1:
        return title_hits[0]
    pool = title_hits or rows
    # Prefer visible (non-minimized) windows; if the topmost visible match is
    # already active and another visible match exists, cycle to the other one.
    visible = [r for r in pool if not r.minimized]
    if visible:
        if same(visible[0].target, target):
            non_active = [r for r in visible if not same(r.target, target)]
            if non_active:
                return non_active[0]
        return visible[0]
    return pool[0]


def _builtin_exe(name):
    exe = BUILTIN_APPS.get(name.casefold())
    if not exe:
        return None
    if exe == "ms-settings:":
        return exe
    if exe == "wt.exe":
        local = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/WindowsApps/wt.exe"
        return str(local) if local.is_file() else None
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    for candidate in (sys_root / "System32" / exe, sys_root / exe):
        if candidate.is_file():
            return str(candidate)
    return None


_KNOWN_APP_KEYS = {
    "chrome": frozenset({"chrome"}),
    "edge": frozenset({"edge", "msedge"}),
    "firefox": frozenset({"firefox"}),
    "brave": frozenset({"brave"}),
    "vivaldi": frozenset({"vivaldi"}),
    "opera": frozenset({"opera"}),
    "notepad": frozenset({"notepad"}),
    "calculator": frozenset({"calculator", "calculatorapp"}),
    "calc": frozenset({"calculator", "calculatorapp"}),
    "file explorer": frozenset({"fileexplorer", "explorer"}),
    "explorer": frozenset({"fileexplorer", "explorer"}),
    "paint": frozenset({"paint", "mspaint"}),
    "mspaint": frozenset({"paint", "mspaint"}),
    "task manager": frozenset({"taskmgr", "taskmanager"}),
    "snipping tool": frozenset({"snippingtool"}),
    "cmd": frozenset({"cmd"}),
    "command prompt": frozenset({"cmd"}),
    "powershell": frozenset({"powershell"}),
    "windows powershell": frozenset({"powershell"}),
    "terminal": frozenset({"wt", "windowsterminal"}),
    "windows terminal": frozenset({"wt", "windowsterminal"}),
    "settings": frozenset({"settings"}),
    "windows settings": frozenset({"settings"}),
    "word": frozenset({"word", "winword"}),
    "microsoft word": frozenset({"word", "winword"}),
    "excel": frozenset({"excel"}),
    "microsoft excel": frozenset({"excel"}),
    "powerpoint": frozenset({"powerpoint", "powerpnt"}),
    "microsoft powerpoint": frozenset({"powerpoint", "powerpnt"}),
    "vscode": frozenset({"visualstudiocode", "code", "vscode"}),
    "vs code": frozenset({"visualstudiocode", "code", "vscode"}),
    "visual studio code": frozenset({"visualstudiocode", "code", "vscode"}),
    "discord": frozenset({"discord"}),
    "spotify": frozenset({"spotify"}),
}


def open_target(view, name, valid, begin):
    address = link(name)
    raw_name = name.strip()
    name = raw_name.casefold()
    if address:
        browser = _browser_exe(view.target.app) if view.target else None
        if not valid():
            raise Unavailable("Task interrupted.")
        begin()
        if browser:
            subprocess.Popen([browser, address], close_fds=True)
        else:
            os.startfile(address, "open")
        return "Requested browser navigation"
    name = {"google chrome": "chrome", "microsoft edge": "edge", "mozilla firefox": "firefox"}.get(name, name)
    if not re.fullmatch(r"[\w .()+&'-]{1,70}", name) or BLOCKED.search(name):
        raise Unavailable("Choose an ordinary desktop application.")
    known_app = name in BUILTIN_APPS or name in APP_PATHS
    if known_app:
        expected_keys = _KNOWN_APP_KEYS.get(name, frozenset({desktop_windows._key(name)}))
        rows = [r for r in view.windows if desktop_windows._key(r.target.app) in expected_keys]
    else:
        rows = desktop_windows.resolve(Scope(name), view.target, view.windows, [])
        matching_apps = [r for r in rows if desktop_windows._key(r.target.app) == desktop_windows._key(name)]
        if matching_apps:
            rows = matching_apps
    if rows:
        chosen = _choose_matching_window(rows, view.target, raw_name)
        return desktop_windows.operate(chosen, WindowCommand("focus", Scope()), valid, begin,
                                       command_desktop.foreground)
    exe = _app_exe(name) or _builtin_exe(name)
    app_id = None if exe else _installed(name, valid)
    if not valid():
        raise Unavailable("Task interrupted.")
    begin()
    if exe == "ms-settings:":
        os.startfile("ms-settings:", "open")
    elif exe:
        subprocess.Popen([exe], close_fds=True)
    else:
        subprocess.Popen([str(Path(os.environ["SystemRoot"]) / "explorer.exe"),
                          "shell:AppsFolder\\" + app_id], close_fds=True)
    return "Requested app launch"


def arrange_window(view, task, valid, begin):
    """Arrange an open ordinary window across displays via desktop_windows.operate."""
    windows_list, displays = desktop_windows.inventory(view.target)
    rows = desktop_windows.resolve(task.source, view.target, windows_list, displays)
    if not rows:
        raise Unavailable("No matching window found. Name an open app or 'this window'.")
    if task.source.name in ("", "this") and view.target:
        chosen = next((r for r in rows if same(r.target, view.target)), rows[0])
    else:
        chosen = _choose_matching_window(rows, view.target, task.source.name)
    if BLOCKED.search(chosen.target.app) or BLOCKED.search(chosen.title):
        raise Unavailable("Choose an ordinary desktop application.")
    return desktop_windows.operate(chosen, task, valid, begin, command_desktop.foreground)


def focused(target):
    return win.focused_element(target)


@dataclass(frozen=True)
class InputField:
    """An observed destination within a single native window, including browser renderers."""
    window: object
    focus: tuple[str, str]
    container: Hit | None = None

    @classmethod
    def selected(cls, hit):
        return cls(hit.window, (hit.identity, hit.role), hit)

    def accepts(self, target, focus):
        if not same(self.window, target) or not focus or not focus[0] or not self.focus[0]:
            return False
        if self.focus == focus:
            return True
        if not self.container or focus[1] not in ("edit", "combobox", "document"):
            return False
        # A browser can expose its inner editor and its named wrapper as
        # different elements. The live FromPoint path runs leaf to root.
        # A sibling, an enclosing document or missing evidence cannot qualify.
        inner = False
        for row in win.probe_point(target, self.container.center) or ():
            if not isinstance(row, dict):
                continue
            node = row.get("id"), row.get("role")
            if node == self.focus:
                return inner
            if node == focus:
                inner = True
        return False


def _focus_hwnd_for_window(active):
    """Return the focused control HWND inside active.hwnd without failing on hwndCaret drift."""
    if sys.platform != "win32":
        return active.focus
    from utils.windows_input import get_focused_control
    focused_hwnd = get_focused_control()
    if not focused_hwnd:
        return active.focus
    try:
        from ctypes import wintypes
        u = ctypes.windll.user32
        u.GetAncestor.restype = wintypes.HWND
        root = u.GetAncestor(wintypes.HWND(focused_hwnd), 2) or focused_hwnd
        if int(root) == int(active.hwnd):
            return int(focused_hwnd)
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return active.focus


def _vk_keys_for_char(ch: str):
    """Map an ASCII calculator character to Win32 (modifier?, vk) using the active layout."""
    fixed = {
        "=": (13,),
        ".": (0x6E,),  # VK_DECIMAL: inserts OS locale decimal separator on every locale
        ",": (0x6E,),
        "*": (0x6A,),  # VK_MULTIPLY
        "+": (0x6B,),  # VK_ADD
        "-": (0x6D,),  # VK_SUBTRACT
        "/": (0x6F,),  # VK_DIVIDE
    }
    if ch in fixed:
        return fixed[ch]
    if sys.platform != "win32" or len(ch) != 1 or ord(ch) >= 128:
        return None
    try:
        u = ctypes.windll.user32
        fg = u.GetForegroundWindow()
        tid = u.GetWindowThreadProcessId(fg, None) if fg else 0
        layout = u.GetKeyboardLayout(tid)
        packed = int(u.VkKeyScanExW(ord(ch), layout))
        if packed == -1:
            return None
        vk = packed & 0xFF
        shift_state = (packed >> 8) & 0xFF
        if shift_state & 0x06:  # Ctrl/AltGr combos: fall back to Unicode packet
            return None
        return (16, vk) if (shift_state & 0x01) else (vk,)
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _send_spaces(count: int, valid) -> None:
    for _ in range(count):
        if not valid():
            raise Unavailable("Task interrupted.")
        command_desktop._send((32,), valid)


def _send_unicode_segment(segment: str, target_hwnd, valid, *, is_uwp: bool, destination) -> None:
    from utils.input_errors import InputInsertionError
    from utils.windows_input import send_unicode_input
    # Preserve leading and trailing spaces that prepare_dictation_text() strips for dictation.
    lead = len(segment) - len(segment.lstrip(" "))
    if lead == len(segment):
        _send_spaces(lead, valid)
        return
    trimmed_left = segment[lead:]
    trail = len(trimmed_left) - len(trimmed_left.rstrip(" "))
    core = trimmed_left[:len(trimmed_left) - trail] if trail else trimmed_left
    if lead:
        _send_spaces(lead, valid)
    if core:
        chunks = [core[i:i + 8] for i in range(0, len(core), 8)] if is_uwp else [core]
        for chunk in chunks:
            if not valid():
                raise Unavailable("Task interrupted.")
            # The first callback precedes formatting. Check the UIA destination
            # immediately before each real packet, including slow remote chunks.
            preflight = True

            def cancelled():
                nonlocal preflight
                if preflight:
                    preflight = False
                    return not valid()
                return not destination()

            try:
                ok = send_unicode_input(
                    chunk,
                    preserve_formatting=True,
                    cancel_check=cancelled,
                    target_hwnd=target_hwnd,
                )
            except InputInsertionError as exc:
                if exc.events_inserted == 0 and not exc.may_have_inserted:
                    raise Unavailable("Input focus changed. Nothing typed.") from None
                raise Unavailable(str(exc)) from None
            if not ok:
                raise Unavailable("Windows did not accept the text.")
            if is_uwp and len(chunks) > 1:
                time.sleep(.015)
    if trail:
        _send_spaces(trail, valid)


def _deliver_text(text, active, valid, *, expected=None):
    from utils.input_errors import InputInsertionError
    from utils.windows_input import get_class_name, is_console_window, send_unicode_input, try_sendinput_paste
    cls = get_class_name(active.hwnd)
    is_browser = (active.app in win.BROWSER_APPS.values()
                  or any(tok in cls for tok in ("chrome", "mozilla")))
    is_calculator = active.app.casefold() == "calculator"
    is_uwp = is_calculator or cls == "applicationframewindow"
    newline_keys = (16, 13) if is_browser else (13,)
    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
    target_hwnd = _focus_hwnd_for_window(active)

    def destination():
        if not valid():
            return False
        if expected is None:
            return True
        return (focused(active) == expected and valid()
                and same(command_desktop.foreground(), active))

    # Fast clipboard-preserving paste (~40 ms vs ~1.5 s) for long text blocks into ordinary editors.
    if (len(normalized_text) > 120 and active.app in _FAST_PASTE_APPS
            and not is_calculator and not is_console_window(active.hwnd)):
        paste_text = normalized_text.replace("\n", "\r\n") if active.app == "Notepad" else normalized_text
        try:
            if try_sendinput_paste(paste_text, cancel_check=lambda: not destination(), target_hwnd=target_hwnd):
                return
        except InputInsertionError as exc:
            if exc.events_inserted == 0 and not exc.may_have_inserted:
                raise Unavailable("Input focus changed. Nothing typed.") from None
            raise Unavailable(str(exc)) from None

    lines = normalized_text.split("\n")
    for idx, line in enumerate(lines):
        if not destination():
            raise Unavailable("Input focus changed. Task interrupted.")
        if line:
            if is_calculator and all(ch in "0123456789+-*/.,()=% " for ch in line):
                # UWP Calculator drops multi-char VK_PACKET bursts; pace individual VK presses.
                for ch in line:
                    if ch == " ":
                        continue
                    if not valid() or not same(command_desktop.foreground(), active):
                        raise Unavailable("Input focus changed.")
                    vk_seq = _vk_keys_for_char(ch)
                    if vk_seq:
                        command_desktop._send(vk_seq, valid)
                    else:
                        if not send_unicode_input(ch, preserve_formatting=True, cancel_check=lambda: not destination(),
                                                  target_hwnd=target_hwnd):
                            raise Unavailable("Windows did not accept the text.")
                    time.sleep(.020)
            else:
                tab_parts = line.split("\t")
                for t_idx, segment in enumerate(tab_parts):
                    if t_idx and not destination():
                        raise Unavailable("Input focus changed after Tab. Task interrupted.")
                    if segment:
                        _send_unicode_segment(segment, target_hwnd, valid, is_uwp=is_uwp, destination=destination)
                    if t_idx + 1 < len(tab_parts):
                        if not same(command_desktop.foreground(), active) or not valid():
                            raise Unavailable("Input focus changed.")
                        command_desktop._send((9,), destination)
                        time.sleep(.025)
        if idx + 1 < len(lines):
            if not same(command_desktop.foreground(), active) or not valid():
                raise Unavailable("Input focus changed.")
            command_desktop._send(newline_keys, destination)
            time.sleep(.025)


def fill(hit, text, valid, arrived):
    if hit.role not in ("edit", "combobox", "document") or not _valid_type_text(text):
        raise Unavailable("Choose an editable field and valid text (up to 2000 characters).")
    win.dispatch(hit, valid, arrived)
    time.sleep(.1)
    if not valid():
        raise Unavailable("Task interrupted.")
    foc = focused(hit.window)
    if not InputField.selected(hit).accepts(hit.window, foc):
        raise Unavailable("The intended field did not take focus. Nothing typed.")
    active = command_desktop.foreground()
    if not same(active, hit.window) or not valid():
        raise Unavailable("Input focus changed.")
    from utils.windows_input import get_class_name
    label_low = (hit.name or "").casefold()
    if (hit.layer == "dialog" or "file name" in label_low or "filename" in label_low
            or get_class_name(active.hwnd) == "#32770"):
        # Replace default Win32 Save As / Open placeholders (e.g. "*.txt") cleanly.
        command_desktop._send((17, 65), lambda: valid() and focused(active) == foc and valid())
        time.sleep(.03)
    _deliver_text(text, active, valid, expected=foc)
    return "Text sent to selected field"


def type_focused(text, valid, arrived, *, expected=None):
    """Type into the currently focused ordinary control (vision-grounded typing)."""
    if not _valid_type_text(text):
        raise Unavailable("Provide printable text (up to 2000 characters).")
    active = command_desktop.foreground()
    if not active or BLOCKED.search(active.app):
        raise Unavailable("Focus an ordinary desktop window before typing.")
    win.protect(active)
    if not valid():
        raise Unavailable("Task interrupted.")
    arrived(win.cursor())
    _deliver_text(text, active, valid, expected=expected)
    return "Text sent to focused field"


def drag(view, args, valid, arrived=None):
    start = view.pixel(args["x1"], args["y1"])
    end = view.pixel(args["x2"], args["y2"])
    if view.scope == "window":
        if not (win.visible(view.target, start) and win.visible(view.target, end)):
            raise Unavailable("Drag area is covered.")
    else:
        if not (win.point_on_monitor(*start) and win.point_on_monitor(*end)):
            raise Unavailable("Drag point is outside connected monitors.")
    view.check_pixels((args["x1"], args["y1"]), (args["x2"], args["y2"]))
    win.glide(start, valid)
    if not valid() or not win._near(win.cursor(), start, 2) or not win._wait_free(valid):
        raise Unavailable("Drag interrupted.")
    if arrived is not None:
        arrived(start)
    if win._input((2, 0, 0)) != 1:
        raise Unavailable("Windows declined the drag.")
    try:
        from utils.freefall.mapping import normalize_absolute
        screen = win.virtual_screen()
        for i in range(1, 21):
            if not valid():
                raise Unavailable("Drag stopped.")
            pos = tuple(round(a+(b-a)*i/20) for a,b in zip(start, end))
            ok_pos = win.visible(view.target, pos) if view.scope == "window" else win.point_on_monitor(*pos)
            if not ok_pos or win._input((0xC001, *normalize_absolute(*pos, *screen))) != 1:
                raise Unavailable("Drag interrupted.")
            time.sleep(.016)
    finally:
        if win._input((4, 0, 0)) != 1:
            raise Unavailable("Check the mouse button after the drag.")
    return "Drag sent"
