"""Voice Key-Phrase Hotkeys: schema, isolation-safe matcher, hotkey parser, and injector.

This module stays pure Python with zero heavy third-party dependencies and zero
side effects on import so every tier of phrase matching, hotkey parsing, and
platform-gated injection can be unit-tested headlessly on Windows and Linux.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import unicodedata
import uuid


SUPPORTED_MATCH_MODES = ("balanced", "strict")
SUPPORTED_ROUTES = ("ubuntu-gpu-openai", "ubuntu-gpu-only", "private-lan-free", "local-whisper")
SUPPORTED_FEEDBACK_MODES = ("tick", "tick_toast", "silent")
SUPPORTED_SENSITIVITIES = ("snappy", "balanced", "strict_noisy")

MAX_KEY_PHRASES = 100
MAX_PHRASE_LENGTH = 80
MAX_PROMPT_LENGTH = 300
PROMPT_PREFIX = "prompt:"
MAX_ALIASES_PER_ENTRY = 12
DEFAULT_SCROLL_TICKS = 5
WHEEL_DELTA = 120
MOUSEEVENTF_WHEEL = 0x0800
INPUT_MOUSE = 0
MODIFIER_RELEASE_TIMEOUT_S = 0.30
MODIFIER_POLL_INTERVAL_S = 0.015

KEY_PHRASE_ROUTE_CHOICES: tuple[dict[str, str], ...] = (
    {
        "id": "ubuntu-gpu-openai",
        "label": "Ubuntu GPU → OpenAI",
        "detail": "Prefers private LAN Ubuntu GPU, falls back to OpenAI (rejects tiny model).",
    },
    {
        "id": "ubuntu-gpu-only",
        "label": "Ubuntu GPU only",
        "detail": "Private LAN Ubuntu GPU only; never sends audio to OpenAI.",
    },
    {
        "id": "private-lan-free",
        "label": "Private LAN Free (GPU → Tiny)",
        "detail": "Ubuntu GPU then Gateway Tiny on your LAN; zero OpenAI usage.",
    },
    {
        "id": "local-whisper",
        "label": "Local Embedded Whisper",
        "detail": "100% offline using your locally downloaded faster-whisper model.",
    },
)

KEY_PHRASE_FEEDBACK_CHOICES: tuple[dict[str, str], ...] = (
    {
        "id": "tick",
        "label": "Subtle audio tick",
        "detail": "Short quiet sound, zero visual popup or focus steal.",
    },
    {
        "id": "tick_toast",
        "label": "Tick + brief toast",
        "detail": "Quiet sound plus a brief non-activating status toast.",
    },
    {
        "id": "silent",
        "label": "Silent",
        "detail": "Completely silent and invisible.",
    },
)

KEY_PHRASE_MATCH_MODE_CHOICES: tuple[dict[str, str], ...] = (
    {
        "id": "balanced",
        "label": "Balanced",
        "detail": "Exact, space-folded compounds, aliases, and multi-word phonetic match (single words stay strict).",
    },
    {
        "id": "strict",
        "label": "Strict",
        "detail": "Exact, space-folded compounds, and explicit aliases only.",
    },
)

KEY_PHRASE_SENSITIVITY_CHOICES: tuple[dict[str, str], ...] = (
    {
        "id": "snappy",
        "label": "Snappy",
        "detail": "Faster trigger (400 ms pre-silence, 280 ms end hangover).",
    },
    {
        "id": "balanced",
        "label": "Balanced",
        "detail": "Recommended isolation (550 ms pre-silence, 350 ms end hangover).",
    },
    {
        "id": "strict_noisy",
        "label": "Strict noisy room",
        "detail": "Stronger monologue guard and noise margin (750 ms pre-silence, 420 ms hangover).",
    },
)

INTERNAL_ACTIONS: dict[str, str] = {
    "action:agent_bar": "Open Agent Bar",
    "action:agent_listen": "Start Agent Listening",
    "action:stop_agent": "Stop Agent Task",
    "action:toggle_hands_free": "Toggle Hands-Free Dictation",
    "action:scroll_up": "Scroll up",
    "action:scroll_down": "Scroll down",
}

SCROLL_ACTIONS = frozenset({"action:scroll_up", "action:scroll_down"})

KEY_PHRASE_ACTION_CHOICES: tuple[dict[str, str], ...] = tuple(
    {"id": action_id, "label": label} for action_id, label in INTERNAL_ACTIONS.items()
)

DEFAULT_KEY_PHRASES: tuple[dict[str, Any], ...] = (
    {
        "id": "preset_hey_assistant",
        "phrase": "Hey assistant",
        "target": "action:agent_listen",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_hey_skydive",
        "phrase": "Hey Skydive",
        "target": "ctrl+shift+space",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_escape",
        "phrase": "Escape",
        "target": "escape",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_copy_this",
        "phrase": "Copy this",
        "target": "ctrl+c",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_paste_this",
        "phrase": "Paste this",
        "target": "ctrl+v",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_select_all",
        "phrase": "Select all",
        "target": "ctrl+a",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_cut_this",
        "phrase": "Cut this",
        "target": "ctrl+x",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_scroll_up",
        "phrase": "Scroll up",
        "target": "action:scroll_up",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
    {
        "id": "preset_scroll_down",
        "phrase": "Scroll down",
        "target": "action:scroll_down",
        "aliases": [],
        "enabled": True,
        "single_word_fuzzy": False,
    },
)

TIER_LABELS: dict[str, str] = {
    "exact": "Tier 1 · Exact",
    "compound": "Tier 2 · Compound",
    "alias": "Tier 3 · Alias",
    "fuzzy": "Tier 4 · Phonetic/Fuzzy",
}

# Canonical modifier order & mappings: canonical -> (vk, display_label, pyautogui_key)
_MODIFIER_ORDER = ("ctrl", "alt", "shift", "win")
_MODIFIERS: dict[str, tuple[int, str, str]] = {
    "ctrl": (0x11, "Ctrl", "ctrl"),
    "alt": (0x12, "Alt", "alt"),
    "shift": (0x10, "Shift", "shift"),
    "win": (0x5B, "Win", "win"),
}
_MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctl": "ctrl",
    "alt": "alt",
    "option": "alt",
    "opt": "alt",
    "shift": "shift",
    "win": "win",
    "windows": "win",
    "meta": "win",
    "super": "win",
    "cmd": "win",
    "command": "win",
}

# Primary keys: canonical -> (vk, display_label, pyautogui_key)
_PRIMARY_KEYS: dict[str, tuple[int, str, str]] = {
    **{chr(c): (ord(chr(c).upper()), chr(c).upper(), chr(c)) for c in range(ord("a"), ord("z") + 1)},
    **{str(d): (0x30 + d, str(d), str(d)) for d in range(10)},
    **{f"f{n}": (0x70 + n - 1, f"F{n}", f"f{n}") for n in range(1, 25)},
    "space": (0x20, "Space", "space"),
    "enter": (0x0D, "Enter", "enter"),
    "tab": (0x09, "Tab", "tab"),
    "escape": (0x1B, "Esc", "esc"),
    "backspace": (0x08, "Backspace", "backspace"),
    "delete": (0x2E, "Delete", "delete"),
    "insert": (0x2D, "Insert", "insert"),
    "home": (0x24, "Home", "home"),
    "end": (0x23, "End", "end"),
    "pageup": (0x21, "Page Up", "pageup"),
    "pagedown": (0x22, "Page Down", "pagedown"),
    "up": (0x26, "Up", "up"),
    "down": (0x28, "Down", "down"),
    "left": (0x25, "Left", "left"),
    "right": (0x27, "Right", "right"),
    "printscreen": (0x2C, "Print Screen", "printscreen"),
    "pause": (0x13, "Pause", "pause"),
    "capslock": (0x14, "Caps Lock", "capslock"),
    "-": (0xBD, "-", "-"),
    "=": (0xBB, "=", "="),
    "[": (0xDB, "[", "["),
    "]": (0xDD, "]", "]"),
    "\\": (0xDC, "\\", "\\"),
    ";": (0xBA, ";", ";"),
    "'": (0xDE, "'", "'"),
    ",": (0xBC, ",", ","),
    ".": (0xBE, ".", "."),
    "/": (0xBF, "/", "/"),
    "`": (0xC0, "`", "`"),
}

_PRIMARY_ALIASES: dict[str, str] = {
    "spacebar": "space",
    "return": "enter",
    "ret": "enter",
    "esc": "escape",
    "bksp": "backspace",
    "back": "backspace",
    "del": "delete",
    "ins": "insert",
    "pgup": "pageup",
    "page_up": "pageup",
    "pgdn": "pagedown",
    "pgdown": "pagedown",
    "page_down": "pagedown",
    "arrowup": "up",
    "arrow_up": "up",
    "arrowdown": "down",
    "arrow_down": "down",
    "arrowleft": "left",
    "arrow_left": "left",
    "arrowright": "right",
    "arrow_right": "right",
    "prtsc": "printscreen",
    "print_screen": "printscreen",
    "caps_lock": "capslock",
    "minus": "-",
    "equal": "=",
    "equals": "=",
    "plus": "=",
    "bracketleft": "[",
    "lbracket": "[",
    "bracketright": "]",
    "rbracket": "]",
    "backslash": "\\",
    "semicolon": ";",
    "apostrophe": "'",
    "quote": "'",
    "comma": ",",
    "period": ".",
    "dot": ".",
    "slash": "/",
    "grave": "`",
    "backtick": "`",
    "tilde": "`",
}

_BLOCKED_HOTKEYS: dict[str, str] = {
    "ctrl+alt+delete": "Ctrl+Alt+Delete is reserved by the operating system.",
}

_WARN_HOTKEYS: dict[str, str] = {
    "win+l": "Win+L immediately locks your Windows desktop.",
    "alt+f4": "Alt+F4 closes the currently focused window.",
}

_PHYSICAL_MODIFIER_AND_MOUSE_VKS = (1, 2, 4, 16, 17, 18, 91, 92)
_PHYSICAL_MODIFIER_VKS = (16, 17, 18, 91, 92)


def default_key_phrases() -> list[dict[str, Any]]:
    """Return a fresh deep copy of the 8 pre-seeded starter presets."""
    return [
        {
            "id": str(item["id"]),
            "phrase": str(item["phrase"]),
            "target": str(item["target"]),
            "aliases": list(item["aliases"]),
            "enabled": bool(item["enabled"]),
            "single_word_fuzzy": bool(item["single_word_fuzzy"]),
        }
        for item in DEFAULT_KEY_PHRASES
    ]


@dataclass(frozen=True)
class TargetValidation:
    valid: bool
    canonical: str = ""
    label: str = ""
    target_type: str = ""  # "hotkey" | "action" | "prompt" | ""
    vks: tuple[int, ...] = ()
    pyautogui_keys: tuple[str, ...] = ()
    warning: str = ""
    error: str = ""

    def to_ui_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "canonical": self.canonical,
            "label": self.label,
            "targetType": self.target_type,
            "warning": self.warning,
            "error": self.error,
        }


def validate_target(raw: object) -> TargetValidation:
    """Validate an `action:*` target, a `prompt:*` Assistant macro, or an OS hotkey combo."""
    text = str(raw or "").strip()
    if not text:
        return TargetValidation(False, error="Choose an OS hotkey combo, CtrlSpeak action, or Assistant prompt.")

    lowered = text.casefold()
    if lowered.startswith("action:"):
        if lowered in INTERNAL_ACTIONS:
            return TargetValidation(
                True,
                canonical=lowered,
                label=INTERNAL_ACTIONS[lowered],
                target_type="action",
            )
        return TargetValidation(False, error=f"Unsupported CtrlSpeak action: {text}")

    if lowered.startswith(PROMPT_PREFIX):
        body = " ".join(text[len(PROMPT_PREFIX):].strip().split())
        if not body:
            return TargetValidation(False, error="Enter an Assistant instruction (1 to 300 characters).")
        if len(body) > MAX_PROMPT_LENGTH:
            return TargetValidation(False, error=f"Assistant prompt must be at most {MAX_PROMPT_LENGTH} characters.")
        if not body.isprintable():
            return TargetValidation(False, error="Assistant prompt must contain printable characters only.")
        short = (body[:44].rstrip() + "…") if len(body) > 45 else body
        return TargetValidation(
            True,
            canonical=f"{PROMPT_PREFIX}{body}",
            label=f"Ask: {short}",
            target_type="prompt",
        )

    # Support combos like "ctrl++" by preserving a trailing '+' as the '='/'+' key
    # while normally splitting on '+'.
    if lowered == "+":
        parts = ["plus"]
    elif lowered.endswith("++"):
        parts = [p.strip() for p in lowered[:-2].split("+") if p.strip()] + ["plus"]
    else:
        raw_parts = lowered.split("+")
        if any(not p.strip() for p in raw_parts):
            return TargetValidation(False, error="Use '+' between keys, e.g. ctrl+shift+space.")
        parts = [p.strip() for p in raw_parts]

    modifiers: set[str] = set()
    primary: str | None = None
    for token in parts:
        if token in _MODIFIER_ALIASES:
            mod = _MODIFIER_ALIASES[token]
            if mod in modifiers:
                return TargetValidation(False, error=f"Duplicate modifier '{mod}' in hotkey.")
            modifiers.add(mod)
            continue
        mapped = _PRIMARY_ALIASES.get(token, token)
        if mapped in _PRIMARY_KEYS:
            if primary is not None:
                return TargetValidation(False, error="Hotkeys accept modifiers plus one primary key.")
            primary = mapped
            continue
        return TargetValidation(False, error=f"Unsupported key '{token}'.")

    if primary is None:
        return TargetValidation(False, error="Add a primary key (for example ctrl+c or ctrl+shift+space).")

    ordered_mods = [m for m in _MODIFIER_ORDER if m in modifiers]
    canonical = "+".join((*ordered_mods, primary))
    if canonical in _BLOCKED_HOTKEYS:
        return TargetValidation(False, error=_BLOCKED_HOTKEYS[canonical])

    vks = tuple(_MODIFIERS[m][0] for m in ordered_mods) + (_PRIMARY_KEYS[primary][0],)
    labels = tuple(_MODIFIERS[m][1] for m in ordered_mods) + (_PRIMARY_KEYS[primary][1],)
    py_keys = tuple(_MODIFIERS[m][2] for m in ordered_mods) + (_PRIMARY_KEYS[primary][2],)
    return TargetValidation(
        True,
        canonical=canonical,
        label=" + ".join(labels),
        target_type="hotkey",
        vks=vks,
        pyautogui_keys=py_keys,
        warning=_WARN_HOTKEYS.get(canonical, ""),
    )


def normalize_target(target: object) -> str:
    """Validate and return the canonical target string, raising ValueError on failure."""
    parsed = validate_target(target)
    if not parsed.valid:
        raise ValueError(parsed.error)
    return parsed.canonical


def format_target_label(target: str) -> str:
    parsed = validate_target(target)
    return parsed.label if parsed.valid else str(target or "")


# ---------------- Phrase Normalization & Matching ----------------

_NON_WORD_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_UNDERSCORE_RE = re.compile(r"_+")


def normalize_tokens(text: object) -> tuple[str, ...]:
    """NFKC -> casefold -> strip punctuation/underscores -> whitespace tokens."""
    if not isinstance(text, str):
        return ()
    s = unicodedata.normalize("NFKC", text).casefold()
    # Keep contractions/possessives compact rather than splitting "don't" into two words.
    s = s.replace("\u2019", "'").replace("'", "")
    s = _NON_WORD_RE.sub(" ", s)
    s = _UNDERSCORE_RE.sub(" ", s)
    return tuple(tok for tok in s.split() if tok)


def normalize_phrase(text: object) -> str:
    return " ".join(normalize_tokens(text))


def compact_phrase(tokens: Sequence[str]) -> str:
    return "".join(tokens)


def parse_aliases(raw: object) -> list[str]:
    """Parse aliases from a list/tuple of strings or a comma-separated string."""
    items: list[str] = []
    if raw is None:
        return items
    if isinstance(raw, str):
        candidates = [part.strip() for part in raw.split(",")]
    elif isinstance(raw, (list, tuple)):
        candidates = [str(part).strip() for part in raw if isinstance(part, str)]
        if len(candidates) != len(raw):
            raise ValueError("Aliases must be strings.")
    else:
        raise ValueError("Aliases must be a list of strings or a comma-separated string.")

    seen: set[str] = set()
    for alias in candidates:
        if not alias:
            continue
        if len(alias) > MAX_PHRASE_LENGTH:
            raise ValueError(f"Each alias must be at most {MAX_PHRASE_LENGTH} characters.")
        norm = normalize_phrase(alias)
        if not norm:
            raise ValueError("Aliases must contain at least one letter or digit.")
        if norm in seen:
            continue
        seen.add(norm)
        items.append(alias)
    if len(items) > MAX_ALIASES_PER_ENTRY:
        raise ValueError(f"A phrase supports at most {MAX_ALIASES_PER_ENTRY} aliases.")
    return items


def normalize_key_phrase_entry(raw: object, *, generate_id: bool = True) -> dict[str, Any]:
    """Validate and normalize one persisted key-phrase entry."""
    if not isinstance(raw, Mapping):
        raise ValueError("Key phrase entry must be an object.")
    entry_id = str(raw.get("id") or "").strip()
    if not entry_id:
        if not generate_id:
            raise ValueError("Key phrase entry requires a non-empty id.")
        entry_id = f"kp_{uuid.uuid4().hex[:10]}"
    if len(entry_id) > 64:
        raise ValueError("Key phrase id is too long.")

    phrase_raw = raw.get("phrase")
    if not isinstance(phrase_raw, str):
        raise ValueError("Phrase must be text.")
    phrase = " ".join(phrase_raw.strip().split())
    if not phrase or len(phrase) > MAX_PHRASE_LENGTH:
        raise ValueError(f"Enter a phrase between 1 and {MAX_PHRASE_LENGTH} characters.")
    if not normalize_tokens(phrase):
        raise ValueError("Phrase must contain at least one letter or digit.")

    target_check = validate_target(raw.get("target"))
    if not target_check.valid:
        raise ValueError(target_check.error)

    aliases = parse_aliases(raw.get("aliases", []))
    phrase_norm = normalize_phrase(phrase)
    aliases = [a for a in aliases if normalize_phrase(a) != phrase_norm]

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("Enabled flag must be true or false.")

    swf = raw.get("single_word_fuzzy", raw.get("singleWordFuzzy", False))
    if not isinstance(swf, bool):
        raise ValueError("Close-pronunciation flag must be true or false.")

    return {
        "id": entry_id,
        "phrase": phrase,
        "target": target_check.canonical,
        "aliases": aliases,
        "enabled": enabled,
        "single_word_fuzzy": swf,
    }


def is_valid_key_phrases_setting(value: object) -> bool:
    """Strict validator for settings.json `key_phrases`."""
    if not isinstance(value, list) or len(value) > MAX_KEY_PHRASES:
        return False
    seen_ids: set[str] = set()
    for item in value:
        try:
            normalized = normalize_key_phrase_entry(item, generate_id=False)
        except ValueError:
            return False
        if normalized["id"] in seen_ids:
            return False
        seen_ids.add(normalized["id"])
    return True


def entry_to_ui_dict(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one storage entry into the public QML row shape."""
    parsed = validate_target(entry.get("target"))
    aliases = list(entry.get("aliases") or [])
    return {
        "id": str(entry.get("id") or ""),
        "phrase": str(entry.get("phrase") or ""),
        "target": parsed.canonical if parsed.valid else str(entry.get("target") or ""),
        "targetType": parsed.target_type if parsed.valid else "",
        "targetLabel": parsed.label if parsed.valid else str(entry.get("target") or ""),
        "aliases": aliases,
        "aliasesText": ", ".join(aliases),
        "enabled": bool(entry.get("enabled", True)),
        "singleWordFuzzy": bool(entry.get("single_word_fuzzy", entry.get("singleWordFuzzy", False))),
    }


def max_speech_ms_for_phrases(entries: Sequence[Mapping[str, Any]]) -> int:
    """Adaptive Stage-1 ceiling: clamp(max_enabled_words * 550 + 650, 1500, 2800) ms."""
    max_words = 0
    for entry in entries:
        if not entry.get("enabled", True):
            continue
        max_words = max(max_words, len(normalize_tokens(entry.get("phrase", ""))))
        for alias in entry.get("aliases") or ():
            max_words = max(max_words, len(normalize_tokens(alias)))
    if max_words <= 0:
        max_words = 2
    return max(1500, min(2800, max_words * 550 + 650))


# ---------------- Pure-Python Metaphone + Damerau-Levenshtein ----------------

_VOWELS = frozenset("aeiou")


def phonetic_key(word: str) -> str:
    """Compact Metaphone-style English phonetic key (~60 LOC, zero external deps)."""
    ascii_word = unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode("ascii").lower()
    letters = "".join(ch for ch in ascii_word if "a" <= ch <= "z")
    if not letters:
        return "".join(ch for ch in word if ch.isdigit())

    # Collapse consecutive duplicate letters except 'c' (e.g. "accent" vs "coppy").
    deduped: list[str] = []
    for ch in letters:
        if deduped and deduped[-1] == ch and ch != "c":
            continue
        deduped.append(ch)
    s = "".join(deduped)

    if len(s) >= 2 and s[:2] in {"kn", "gn", "pn", "ae", "wr"}:
        s = s[1:]
    elif s.startswith("wh"):
        s = "w" + s[2:]
    elif s.startswith("x"):
        s = "s" + s[1:]

    out: list[str] = []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        nxt = s[i + 1] if i + 1 < n else ""
        nxt2 = s[i + 2] if i + 2 < n else ""
        prev = s[i - 1] if i > 0 else ""

        if ch in _VOWELS:
            if i == 0:
                out.append(ch.upper())
        elif ch == "b":
            if not (i == n - 1 and prev == "m"):
                out.append("B")
        elif ch == "c":
            if nxt == "h":
                out.append("X")
                i += 1
            elif nxt == "k":
                out.append("K")
                i += 1
            elif nxt in "eiy":
                out.append("S")
            else:
                out.append("K")
        elif ch == "d":
            if nxt == "g" and nxt2 in "eiy":
                out.append("J")
                i += 1
            else:
                out.append("T")
        elif ch == "g":
            if nxt == "h":
                if i == 0:
                    out.append("K")
                i += 1
            elif nxt == "n" and i + 1 == n - 1:
                pass
            elif nxt in "eiy":
                out.append("J")
            else:
                out.append("K")
        elif ch == "h":
            if (i == 0 or prev not in "csptg") and (nxt in _VOWELS or i == 0):
                out.append("H")
        elif ch == "p":
            if nxt == "h":
                out.append("F")
                i += 1
            else:
                out.append("P")
        elif ch == "q":
            out.append("K")
        elif ch == "s":
            if nxt == "h":
                out.append("X")
                i += 1
            else:
                out.append("S")
        elif ch == "t":
            if nxt == "h":
                out.append("0")
                i += 1
            elif nxt == "i" and nxt2 in "ao":
                out.append("X")
            else:
                out.append("T")
        elif ch == "v":
            out.append("F")
        elif ch in "wy":
            if nxt in _VOWELS:
                out.append(ch.upper())
        elif ch == "x":
            out.append("KS")
        elif ch == "z":
            out.append("S")
        else:
            out.append(ch.upper())
        i += 1
    return "".join(out)


def damerau_levenshtein(a: str, b: str) -> int:
    """Optimal string alignment (Damerau-Levenshtein) edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = list(range(lb + 1))
    prev1 = [0] * (lb + 1)
    curr = [0] * (lb + 1)
    for i in range(1, la + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = min(
                prev1[j] + 1 if i > 1 else prev2[j] + 1,
                curr[j - 1] + 1,
                (prev1[j - 1] if i > 1 else prev2[j - 1]) + cost,
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, prev2[j - 2] + 1)
            curr[j] = best
        if i == 1:
            prev1 = curr[:]
        else:
            prev2, prev1 = prev1, curr[:]
    return prev1[lb]


def _similarity(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return 1.0 - (damerau_levenshtein(a, b) / denom)


def _passes_isolation_gate(heard_tokens: tuple[str, ...], target_tokens: tuple[str, ...]) -> bool:
    """Hard isolation pre-filter (NEVER bypassed)."""
    w = len(target_tokens)
    if not heard_tokens or w <= 0:
        return False
    if not (max(1, w - 1) <= len(heard_tokens) <= w + 1):
        return False
    heard_compact = compact_phrase(heard_tokens)
    target_compact = compact_phrase(target_tokens)
    max_len_diff = max(2, len(target_compact) // 4)
    return abs(len(heard_compact) - len(target_compact)) <= max_len_diff


def _fuzzy_score(
    heard_tokens: tuple[str, ...],
    target_tokens: tuple[str, ...],
    *,
    single_word_fuzzy: bool,
) -> float | None:
    """Evaluate Tier-4 bounded phonetic + Damerau-Levenshtein match.

    Returns a confidence score in (0, 1] when matched, or None on rejection.
    """
    w = len(target_tokens)
    heard_compact = compact_phrase(heard_tokens)
    target_compact = compact_phrase(target_tokens)

    # Single-word guard: fuzzy OFF by default so "Escape" never triggers on
    # "Mistake" or "Landscape". Optional per-row opt-in still stays very strict.
    if w == 1:
        if not single_word_fuzzy:
            return None
        if len(target_compact) < 6 or len(heard_tokens) != 1:
            return None
        pk_h, pk_t = phonetic_key(heard_compact), phonetic_key(target_compact)
        if not pk_h or not pk_t or pk_h[0] != pk_t[0]:
            return None
        dist = damerau_levenshtein(heard_compact, target_compact)
        if dist <= 1:
            return _similarity(heard_compact, target_compact)
        return None

    # Multi-word guard: short 2-word phrases (<8 compact chars like "cut this")
    # stay strict (Tiers 1-3 only) to avoid short homophone false triggers.
    if len(target_compact) < 8:
        return None

    compact_dist = damerau_levenshtein(heard_compact, target_compact)
    compact_sim = 1.0 - (compact_dist / max(len(heard_compact), len(target_compact), 1))

    # Case 1: heard merged into fewer tokens (e.g. "hayskydive" vs "hey skydive")
    if len(heard_tokens) == w - 1:
        pk_h, pk_t = phonetic_key(heard_compact), phonetic_key(target_compact)
        if pk_h and pk_h == pk_t and compact_sim >= 0.78 and compact_dist <= 2:
            return compact_sim
        if compact_dist <= 1 and pk_h[:1] == pk_t[:1] and compact_sim >= 0.85:
            return compact_sim
        return None

    # Build W-token alignments (exact W tokens, or merging one adjacent pair when W+1).
    alignments: list[tuple[str, ...]] = []
    if len(heard_tokens) == w:
        alignments.append(heard_tokens)
    elif len(heard_tokens) == w + 1:
        for idx in range(w):
            merged = heard_tokens[:idx] + (heard_tokens[idx] + heard_tokens[idx + 1],) + heard_tokens[idx + 2:]
            alignments.append(merged)
    else:
        return None

    best: float | None = None
    for aligned in alignments:
        # (a) Full-alignment phonetic match (e.g. "Paced this" -> "Paste this",
        #     "Hay skydive" -> "Hey skydive", "Hay sky dive" -> "Hey skydive").
        all_phonetic = True
        for h_tok, t_tok in zip(aligned, target_tokens):
            if h_tok == t_tok:
                continue
            pk_h, pk_t = phonetic_key(h_tok), phonetic_key(t_tok)
            if not pk_h or pk_h != pk_t:
                all_phonetic = False
                break
        if all_phonetic and compact_sim >= 0.65:
            best = max(best or 0.0, compact_sim)
            continue

        # (b) Bounded per-token edit distance <= 1 on tokens len >= 4 with same onset,
        #     total edit distance <= 2, and overall similarity >= 0.82.
        total_dist = 0
        all_edit_ok = True
        for h_tok, t_tok in zip(aligned, target_tokens):
            if h_tok == t_tok:
                continue
            if len(t_tok) < 4 or len(h_tok) < 3:
                all_edit_ok = False
                break
            pk_h, pk_t = phonetic_key(h_tok), phonetic_key(t_tok)
            if not pk_h or not pk_t or pk_h[0] != pk_t[0]:
                all_edit_ok = False
                break
            dist = damerau_levenshtein(h_tok, t_tok)
            if dist > 1:
                all_edit_ok = False
                break
            total_dist += dist
        if all_edit_ok and total_dist <= 2 and compact_sim >= 0.82:
            best = max(best or 0.0, compact_sim)

    return best


@dataclass(frozen=True)
class PhraseMatchResult:
    matched: bool
    entry_id: str = ""
    phrase: str = ""
    target: str = ""
    target_type: str = ""
    target_label: str = ""
    tier: str = ""  # "exact" | "compound" | "alias" | "fuzzy" | ""
    tier_label: str = ""
    summary: str = ""
    reason: str = ""
    score: float = 0.0

    def to_ui_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "entryId": self.entry_id,
            "phrase": self.phrase,
            "target": self.target,
            "targetType": self.target_type,
            "targetLabel": self.target_label,
            "tier": self.tier,
            "tierLabel": self.tier_label,
            "summary": self.summary,
            "reason": self.reason,
        }


def _build_hit(entry: Mapping[str, Any], tier: str, score: float = 1.0) -> PhraseMatchResult:
    parsed = validate_target(entry.get("target"))
    tier_label = TIER_LABELS.get(tier, tier)
    target_label = parsed.label if parsed.valid else str(entry.get("target") or "")
    return PhraseMatchResult(
        matched=True,
        entry_id=str(entry.get("id") or ""),
        phrase=str(entry.get("phrase") or ""),
        target=parsed.canonical if parsed.valid else str(entry.get("target") or ""),
        target_type=parsed.target_type if parsed.valid else "",
        target_label=target_label,
        tier=tier,
        tier_label=tier_label,
        summary=f"Matched ({tier_label}) → {target_label}",
        reason="matched",
        score=score,
    )


def explain_match(
    transcript: object,
    entries: Sequence[Mapping[str, Any]],
    *,
    match_mode: str = "balanced",
) -> PhraseMatchResult:
    """Evaluate one isolated transcript against enabled key phrases (4 tiers, zero side effects)."""
    heard_tokens = normalize_tokens(transcript)
    if not heard_tokens:
        return PhraseMatchResult(
            False,
            summary="Rejected (Empty transcript)",
            reason="empty_input",
        )

    enabled_entries = [e for e in entries if isinstance(e, Mapping) and e.get("enabled", True)]
    if not enabled_entries:
        return PhraseMatchResult(
            False,
            summary="Rejected (No enabled key phrases)",
            reason="no_enabled_phrases",
        )

    heard_norm = " ".join(heard_tokens)
    heard_compact = compact_phrase(heard_tokens)
    mode = match_mode if match_mode in SUPPORTED_MATCH_MODES else "balanced"

    passed_any_gate = False

    # Tier 1: Normalized exact phrase match
    for entry in enabled_entries:
        t_tokens = normalize_tokens(entry.get("phrase", ""))
        if not _passes_isolation_gate(heard_tokens, t_tokens):
            continue
        passed_any_gate = True
        if heard_norm == " ".join(t_tokens):
            return _build_hit(entry, "exact", 1.0)

    # Tier 2: Space/hyphen-folded compound match
    for entry in enabled_entries:
        t_tokens = normalize_tokens(entry.get("phrase", ""))
        if not _passes_isolation_gate(heard_tokens, t_tokens):
            continue
        passed_any_gate = True
        if heard_compact == compact_phrase(t_tokens):
            return _build_hit(entry, "compound", 0.99)

    # Tier 3: User aliases (exact or compound)
    for entry in enabled_entries:
        for alias in entry.get("aliases") or ():
            a_tokens = normalize_tokens(alias)
            if not _passes_isolation_gate(heard_tokens, a_tokens):
                continue
            passed_any_gate = True
            if heard_norm == " ".join(a_tokens) or heard_compact == compact_phrase(a_tokens):
                return _build_hit(entry, "alias", 0.98)

    # Tier 4: Bounded phonetic + edit-distance fuzzy match (Balanced mode only)
    if mode == "balanced":
        fuzzy_hits: list[tuple[float, Mapping[str, Any]]] = []
        for entry in enabled_entries:
            t_tokens = normalize_tokens(entry.get("phrase", ""))
            if not _passes_isolation_gate(heard_tokens, t_tokens):
                continue
            passed_any_gate = True
            score = _fuzzy_score(
                heard_tokens,
                t_tokens,
                single_word_fuzzy=bool(entry.get("single_word_fuzzy", entry.get("singleWordFuzzy", False))),
            )
            if score is not None:
                fuzzy_hits.append((score, entry))
        if len(fuzzy_hits) == 1:
            return _build_hit(fuzzy_hits[0][1], "fuzzy", fuzzy_hits[0][0])
        if len(fuzzy_hits) > 1:
            # Ambiguous Tier-4 collision -> reject both rather than guessing.
            return PhraseMatchResult(
                False,
                summary="Rejected (Ambiguous fuzzy match between multiple phrases)",
                reason="ambiguous_fuzzy_match",
            )

    if not passed_any_gate:
        word_count = len(heard_tokens)
        label = "1 word" if word_count == 1 else f"{word_count} words"
        return PhraseMatchResult(
            False,
            summary=f"Rejected (Isolation gate: {label})",
            reason="isolation_gate",
        )

    return PhraseMatchResult(
        False,
        summary="Rejected (No matching key phrase)",
        reason="no_match",
    )


def match_key_phrase(
    transcript: object,
    entries: Sequence[Mapping[str, Any]],
    *,
    match_mode: str = "balanced",
) -> PhraseMatchResult | None:
    result = explain_match(transcript, entries, match_mode=match_mode)
    return result if result.matched else None


# ---------------- Hotkey, Scroll & Action Injection ----------------

@dataclass(frozen=True)
class InjectionResult:
    ok: bool
    reason: str
    target: str
    target_type: str


def _wait_for_physical_release(
    vks: Sequence[int],
    *,
    timeout_s: float = MODIFIER_RELEASE_TIMEOUT_S,
    poll_s: float = MODIFIER_POLL_INTERVAL_S,
    get_async_key_state: Callable[[int], int] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> bool:
    if get_async_key_state is None:
        if sys.platform != "win32":
            return True
        get_async_key_state = ctypes.windll.user32.GetAsyncKeyState
    deadline = monotonic_fn() + max(0.0, timeout_s)
    while True:
        if not any(get_async_key_state(vk) & 0x8000 for vk in vks):
            return True
        if monotonic_fn() >= deadline:
            return False
        sleep_fn(poll_s)


def _inject_windows_hotkey(
    vks: tuple[int, ...],
    *,
    valid: Callable[[], bool] | None = None,
    desktop_check: Callable[[], bool] | None = None,
    get_async_key_state: Callable[[int], int] | None = None,
    send_input_fn: Callable[[int, Any, int], int] | None = None,
    scan_and_flags_fn: Callable[[int], tuple[int, int]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> tuple[bool, str]:
    from utils import command_desktop, screen_windows
    import utils.windows_input as windows_input

    check = desktop_check or screen_windows._default_input_desktop
    if not check():
        return False, "protected_desktop"

    if not _wait_for_physical_release(
        _PHYSICAL_MODIFIER_AND_MOUSE_VKS,
        get_async_key_state=get_async_key_state,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
    ):
        return False, "modifiers_held"

    resolve_scan = scan_and_flags_fn or command_desktop._vk_scan_and_flags
    key_specs = [(vk, *resolve_scan(vk)) for vk in vks]
    events = (
        [windows_input._keyboard_event(vk=vk, code=scan, flags=flags) for vk, scan, flags in key_specs]
        + [
            windows_input._keyboard_event(vk=vk, code=scan, flags=flags | windows_input.KEYEVENTF_KEYUP)
            for vk, scan, flags in reversed(key_specs)
        ]
    )
    input_cls = windows_input.INPUT
    packet = (input_cls * len(events))(*events)
    if valid is not None and not valid():
        return False, "Focus or listener changed"
    sender = send_input_fn or windows_input._send_input
    sent = sender(len(events), packet, ctypes.sizeof(input_cls))
    if sent != len(events):
        if sent:
            # Guarantee release of any modifiers/keys that may have gone down.
            for vk, scan, flags in reversed(key_specs[: min(sent, len(key_specs))]):
                release = windows_input._keyboard_event(
                    vk=vk,
                    code=scan,
                    flags=flags | windows_input.KEYEVENTF_KEYUP,
                )
                sender(1, ctypes.byref(release), ctypes.sizeof(input_cls))
        return False, "send_incomplete"
    return True, "injected"


def _inject_windows_scroll(
    ticks: int,
    *,
    valid: Callable[[], bool] | None = None,
    desktop_check: Callable[[], bool] | None = None,
    get_async_key_state: Callable[[int], int] | None = None,
    send_input_fn: Callable[[int, Any, int], int] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> tuple[bool, str]:
    from utils import screen_windows
    import utils.windows_input as windows_input

    check = desktop_check or screen_windows._default_input_desktop
    if not check():
        return False, "protected_desktop"

    # Wait for held Ctrl/Alt/Shift so wheel scroll never zooms a browser unexpectedly.
    if not _wait_for_physical_release(
        _PHYSICAL_MODIFIER_VKS,
        get_async_key_state=get_async_key_state,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
    ):
        return False, "modifiers_held"

    delta = int(ticks) * WHEEL_DELTA
    evt = windows_input.INPUT(type=INPUT_MOUSE)
    evt.union.mi = windows_input.MOUSEINPUT(
        dx=0,
        dy=0,
        mouseData=ctypes.c_uint32(delta & 0xFFFFFFFF).value,
        dwFlags=MOUSEEVENTF_WHEEL,
        time=0,
        dwExtraInfo=0,
    )
    if valid is not None and not valid():
        return False, "Focus or listener changed"
    sender = send_input_fn or windows_input._send_input
    sent = sender(1, ctypes.byref(evt), ctypes.sizeof(windows_input.INPUT))
    if sent != 1:
        return False, "send_incomplete"
    return True, "injected"


def _inject_linux_x11_hotkey(
    pyautogui_keys: tuple[str, ...],
    *,
    sending_event: Any | None = None,
    pyautogui_module: Any | None = None,
) -> tuple[bool, str]:
    from utils.hotkeys import DesktopSessionError, ensure_desktop_automation_supported

    try:
        ensure_desktop_automation_supported()
    except DesktopSessionError:
        return False, "unsupported_session"

    if pyautogui_module is None:
        import pyautogui as pyautogui_module
    if sending_event is not None:
        sending_event.set()
    try:
        pyautogui_module.hotkey(*pyautogui_keys)
    finally:
        if sending_event is not None:
            sending_event.clear()
    return True, "injected"


def _inject_linux_x11_scroll(
    ticks: int,
    *,
    sending_event: Any | None = None,
    pyautogui_module: Any | None = None,
) -> tuple[bool, str]:
    from utils.hotkeys import DesktopSessionError, ensure_desktop_automation_supported

    try:
        ensure_desktop_automation_supported()
    except DesktopSessionError:
        return False, "unsupported_session"

    if pyautogui_module is None:
        import pyautogui as pyautogui_module
    if sending_event is not None:
        sending_event.set()
    try:
        pyautogui_module.scroll(int(ticks))
    finally:
        if sending_event is not None:
            sending_event.clear()
    return True, "injected"


def inject_target(
    target: str,
    *,
    action_handler: Callable[[str], bool] | None = None,
    sending_event: Any | None = None,
    platform: str | None = None,
    valid: Callable[[], bool] | None = None,
    desktop_check: Callable[[], bool] | None = None,
    get_async_key_state: Callable[[int], int] | None = None,
    send_input_fn: Callable[[int, Any, int], int] | None = None,
    scan_and_flags_fn: Callable[[int], tuple[int, int]] | None = None,
    pyautogui_module: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> InjectionResult:
    """Execute one validated OS hotkey, smooth mouse-wheel scroll, or CtrlSpeak action."""
    parsed = validate_target(target)
    if not parsed.valid:
        return InjectionResult(False, "invalid_target", str(target or ""), "")

    plat = platform or sys.platform
    if valid is not None and not valid():
        return InjectionResult(False, "Focus or listener changed", parsed.canonical, parsed.target_type)

    if parsed.target_type == "prompt":
        if action_handler is None:
            return InjectionResult(False, "no_action_handler", parsed.canonical, "prompt")
        ok = bool(action_handler(parsed.canonical))
        return InjectionResult(ok, "prompt_dispatched" if ok else "prompt_failed", parsed.canonical, "prompt")

    if parsed.target_type == "action":
        if parsed.canonical in SCROLL_ACTIONS:
            ticks = DEFAULT_SCROLL_TICKS if parsed.canonical == "action:scroll_up" else -DEFAULT_SCROLL_TICKS
            if plat.startswith("win"):
                ok, reason = _inject_windows_scroll(
                    ticks,
                    valid=valid,
                    desktop_check=desktop_check,
                    get_async_key_state=get_async_key_state,
                    send_input_fn=send_input_fn,
                    sleep_fn=sleep_fn,
                    monotonic_fn=monotonic_fn,
                )
                return InjectionResult(ok, reason, parsed.canonical, "action")
            if plat.startswith("linux"):
                ok, reason = _inject_linux_x11_scroll(
                    ticks,
                    sending_event=sending_event,
                    pyautogui_module=pyautogui_module,
                )
                return InjectionResult(ok, reason, parsed.canonical, "action")
            return InjectionResult(False, "unsupported_platform", parsed.canonical, "action")

        if action_handler is None:
            return InjectionResult(False, "no_action_handler", parsed.canonical, "action")
        ok = bool(action_handler(parsed.canonical))
        return InjectionResult(ok, "action_dispatched" if ok else "action_failed", parsed.canonical, "action")

    # OS hotkey target
    if plat.startswith("win"):
        ok, reason = _inject_windows_hotkey(
            parsed.vks,
            valid=valid,
            desktop_check=desktop_check,
            get_async_key_state=get_async_key_state,
            send_input_fn=send_input_fn,
            scan_and_flags_fn=scan_and_flags_fn,
            sleep_fn=sleep_fn,
            monotonic_fn=monotonic_fn,
        )
        return InjectionResult(ok, reason, parsed.canonical, "hotkey")
    if plat.startswith("linux"):
        ok, reason = _inject_linux_x11_hotkey(
            parsed.pyautogui_keys,
            sending_event=sending_event,
            pyautogui_module=pyautogui_module,
        )
        return InjectionResult(ok, reason, parsed.canonical, "hotkey")
    return InjectionResult(False, "unsupported_platform", parsed.canonical, "hotkey")
