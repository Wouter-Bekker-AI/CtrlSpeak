"""Headless unit tests for Voice Key-Phrase schema, 4-tier matcher, parser, and injector."""
from __future__ import annotations

import ctypes
import sys
import threading
from types import SimpleNamespace

import pytest

from utils import key_phrases as kp

pytestmark = pytest.mark.core_headless


def test_default_key_phrases_contains_all_nine_starter_presets():
    presets = kp.default_key_phrases()
    assert len(presets) == 9
    by_phrase = {item["phrase"]: item["target"] for item in presets}
    assert by_phrase == {
        "Hey assistant": "action:agent_listen",
        "Hey Skydive": "ctrl+shift+space",
        "Escape": "escape",
        "Copy this": "ctrl+c",
        "Paste this": "ctrl+v",
        "Select all": "ctrl+a",
        "Cut this": "ctrl+x",
        "Scroll up": "action:scroll_up",
        "Scroll down": "action:scroll_down",
    }
    assert kp.is_valid_key_phrases_setting(presets) is True
    # Must return fresh copies so caller mutation never leaks into defaults.
    presets[0]["phrase"] = "Mutated"
    assert kp.default_key_phrases()[0]["phrase"] == "Hey assistant"


def test_action_catalog_includes_all_six_builtin_actions():
    ids = [choice["id"] for choice in kp.KEY_PHRASE_ACTION_CHOICES]
    assert ids == [
        "action:agent_bar",
        "action:agent_listen",
        "action:stop_agent",
        "action:toggle_hands_free",
        "action:scroll_up",
        "action:scroll_down",
    ]


@pytest.mark.parametrize(
    ("raw", "expected_canonical", "expected_label", "expected_type", "expected_warning"),
    [
        ("Control + Shift + Spacebar", "ctrl+shift+space", "Ctrl + Shift + Space", "hotkey", ""),
        ("esc", "escape", "Esc", "hotkey", ""),
        ("CTRL+C", "ctrl+c", "Ctrl + C", "hotkey", ""),
        ("shift+alt+f12", "alt+shift+f12", "Alt + Shift + F12", "hotkey", ""),
        ("win+l", "win+l", "Win + L", "hotkey", "Win+L immediately locks your Windows desktop."),
        ("alt+f4", "alt+f4", "Alt + F4", "hotkey", "Alt+F4 closes the currently focused window."),
        ("ctrl+plus", "ctrl+=", "Ctrl + =", "hotkey", ""),
        ("action:agent_bar", "action:agent_bar", "Open Agent Bar", "action", ""),
        ("action:scroll_up", "action:scroll_up", "Scroll up", "action", ""),
        ("action:scroll_down", "action:scroll_down", "Scroll down", "action", ""),
    ],
)
def test_validate_target_accepts_hotkeys_and_actions(
    raw, expected_canonical, expected_label, expected_type, expected_warning
):
    res = kp.validate_target(raw)
    assert res.valid is True
    assert res.canonical == expected_canonical
    assert res.label == expected_label
    assert res.target_type == expected_type
    assert res.warning == expected_warning
    assert res.error == ""


@pytest.mark.parametrize(
    "bad_target",
    [
        "",
        "   ",
        "ctrl+alt+del",
        "ctrl+alt+delete",
        "ctrl+shift",
        "ctrl+ctrl+c",
        "ctrl+a+b",
        "ctrl+unknownkey",
        "ctrl++a",
        "action:nonexistent",
    ],
)
def test_validate_target_rejects_blocked_and_malformed_targets(bad_target):
    res = kp.validate_target(bad_target)
    assert res.valid is False
    assert res.error


def test_four_tier_matching_and_strict_isolation_guards():
    entries = kp.default_key_phrases()
    # Add an explicit alias to "Hey Skydive" to test Tier 3
    skydive_entry = next(e for e in entries if e["id"] == "preset_hey_skydive")
    skydive_entry["aliases"] = ["Hey sky guy"]

    # Tier 1: Normalized exact (punctuation / casing stripped)
    m = kp.explain_match("Hey assistant!", entries)
    assert m.matched and m.tier == "exact" and m.target == "action:agent_listen"

    m = kp.explain_match("Hey, SkyDive!", entries)
    assert m.matched and m.tier == "exact" and m.target == "ctrl+shift+space"

    m = kp.explain_match("Escape.", entries)
    assert m.matched and m.tier == "exact" and m.target == "escape"

    m = kp.explain_match("Scroll up!", entries)
    assert m.matched and m.tier == "exact" and m.target == "action:scroll_up"

    m = kp.explain_match("scroll down", entries)
    assert m.matched and m.tier == "exact" and m.target == "action:scroll_down"

    # Tier 2: Compound space/hyphen folding
    m = kp.explain_match("Hey sky dive", entries)
    assert m.matched and m.tier == "compound" and m.target == "ctrl+shift+space"

    m = kp.explain_match("Heyskydive", entries)
    assert m.matched and m.tier == "compound" and m.target == "ctrl+shift+space"

    # Tier 3: User alias
    m = kp.explain_match("Hey sky guy", entries)
    assert m.matched and m.tier == "alias" and m.target == "ctrl+shift+space"

    # Tier 4: Balanced phonetic + bounded edit-distance fuzzy (multi-word >= 8 compact chars)
    m = kp.explain_match("Hay skydive", entries, match_mode="balanced")
    assert m.matched and m.tier == "fuzzy" and m.target == "ctrl+shift+space"

    m = kp.explain_match("Hay sky dive", entries, match_mode="balanced")
    assert m.matched and m.tier == "fuzzy" and m.target == "ctrl+shift+space"

    m = kp.explain_match("Paced this", entries, match_mode="balanced")
    assert m.matched and m.tier == "fuzzy" and m.target == "ctrl+v"

    # Strict mode disables Tier 4 while keeping Tiers 1-3 active
    assert kp.explain_match("Hay skydive", entries, match_mode="strict").matched is False
    assert kp.explain_match("Paced this", entries, match_mode="strict").matched is False
    assert kp.explain_match("Hey sky dive", entries, match_mode="strict").matched is True
    assert kp.explain_match("Hey sky guy", entries, match_mode="strict").matched is True


@pytest.mark.parametrize(
    "rejected_transcript",
    [
        "Mistake",
        "Landscape",
        "Based this",
        "Cat this",
        "Got this",
        "No copy this",
        "Copy this now",
        "No escape",
        "Escape now",
        "Can you escape this",
        "Hey skydive open chrome",
        "Please copy this paragraph for me",
        "I want to scroll up a bit more",
        "scroll down to the bottom of the page",
        "",
        "...",
    ],
)
def test_isolation_and_false_positive_rejections(rejected_transcript):
    entries = kp.default_key_phrases()
    res = kp.explain_match(rejected_transcript, entries, match_mode="balanced")
    assert res.matched is False, f"Unexpected match for {rejected_transcript!r}: {res}"


def test_single_word_fuzzy_opt_in_and_tier4_tie_break():
    entries = [
        {
            "id": "esc",
            "phrase": "Escape",
            "target": "escape",
            "aliases": [],
            "enabled": True,
            "single_word_fuzzy": True,
        }
    ]
    # Opt-in allows 1-edit same-onset single word (len >= 6)
    m = kp.explain_match("Escap", entries, match_mode="balanced")
    assert m.matched and m.tier == "fuzzy" and m.target == "escape"
    # Still blocks different onset or large distance or extra word
    assert kp.explain_match("Mistake", entries, match_mode="balanced").matched is False
    assert kp.explain_match("Landscape", entries, match_mode="balanced").matched is False
    assert kp.explain_match("No escape", entries, match_mode="balanced").matched is False

    # Ambiguous Tier-4 tie rejects both instead of guessing
    ambiguous = [
        {"id": "a", "phrase": "Paste them", "target": "ctrl+v", "aliases": [], "enabled": True, "single_word_fuzzy": False},
        {"id": "b", "phrase": "Paste then", "target": "ctrl+c", "aliases": [], "enabled": True, "single_word_fuzzy": False},
    ]
    tie = kp.explain_match("Paced tem", ambiguous, match_mode="balanced")
    # Check when two rules actually collide in Tier 4
    ambiguous2 = [
        {"id": "a", "phrase": "Paste them", "target": "ctrl+v", "aliases": [], "enabled": True, "single_word_fuzzy": False},
        {"id": "b", "phrase": "Paste then", "target": "ctrl+c", "aliases": [], "enabled": True, "single_word_fuzzy": False},
    ]
    tie2 = kp.explain_match("Paste thex", ambiguous2, match_mode="balanced")
    assert tie2.matched is False
    assert tie2.reason == "ambiguous_fuzzy_match"


def test_adaptive_max_speech_ceiling():
    one_word = [{"phrase": "Escape", "aliases": [], "enabled": True}]
    two_word = [{"phrase": "Hey Skydive", "aliases": [], "enabled": True}]
    four_word = [{"phrase": "Open my work inbox", "aliases": [], "enabled": True}]
    assert kp.max_speech_ms_for_phrases(one_word) == 1500
    assert kp.max_speech_ms_for_phrases(two_word) == 1750
    assert kp.max_speech_ms_for_phrases(four_word) == 2800


def test_windows_hotkey_injection_guards_and_reverse_cleanup(monkeypatch):
    if not sys.platform.startswith("win"):
        pytest.skip("Win32 INPUT structures only exist on Windows")

    sent_packets = []

    def fake_send(count, ptr, size):
        arr = [ptr[i] for i in range(count)]
        sent_packets.append((count, arr))
        return count

    # 1. Protected desktop (UAC / lock screen) fails closed with zero SendInput calls
    res = kp.inject_target(
        "ctrl+shift+space",
        platform="win32",
        desktop_check=lambda: False,
        get_async_key_state=lambda vk: 0,
        send_input_fn=fake_send,
    )
    assert res.ok is False and res.reason == "protected_desktop"
    assert sent_packets == []

    # 2. Held physical modifier aborts cleanly after timeout
    clock = [0.0]

    def fake_mono():
        return clock[0]

    def fake_sleep(dt):
        clock[0] += dt

    res = kp.inject_target(
        "ctrl+c",
        platform="win32",
        desktop_check=lambda: True,
        get_async_key_state=lambda vk: 0x8000 if vk == 17 else 0,
        send_input_fn=fake_send,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    assert res.ok is False and res.reason == "modifiers_held"
    assert sent_packets == []

    # 3. Clean injection sends downs [ctrl, shift, space] then reverse ups [space, shift, ctrl]
    res = kp.inject_target(
        "ctrl+shift+space",
        platform="win32",
        desktop_check=lambda: True,
        get_async_key_state=lambda vk: 0,
        send_input_fn=fake_send,
        scan_and_flags_fn=lambda vk: (vk & 0xFF, 0),
    )
    assert res.ok is True and res.reason == "injected"
    assert len(sent_packets) == 1
    count, events = sent_packets[0]
    assert count == 6
    assert [e.union.ki.wVk for e in events] == [0x11, 0x10, 0x20, 0x20, 0x10, 0x11]
    assert [bool(e.union.ki.dwFlags & 0x0002) for e in events] == [False, False, False, True, True, True]

    # 4. Partial SendInput triggers guaranteed reverse key-up cleanup
    cleanup_releases = []

    def partial_send(count, ptr, size):
        if count > 1:
            return 2  # Pretend ctrl & shift went down before failure
        cleanup_releases.append((ptr._obj.union.ki.wVk, bool(ptr._obj.union.ki.dwFlags & 0x0002)))
        return 1

    res = kp.inject_target(
        "ctrl+shift+space",
        platform="win32",
        desktop_check=lambda: True,
        get_async_key_state=lambda vk: 0,
        send_input_fn=partial_send,
        scan_and_flags_fn=lambda vk: (vk & 0xFF, 0),
    )
    assert res.ok is False and res.reason == "send_incomplete"
    assert cleanup_releases == [(0x10, True), (0x11, True)]


def test_windows_scroll_injection_sends_mouse_wheel_delta():
    if not sys.platform.startswith("win"):
        pytest.skip("Win32 INPUT structures only exist on Windows")

    captured = []

    def fake_send(count, ptr, size):
        evt = ptr._obj
        captured.append((evt.type, evt.union.mi.dwFlags, ctypes.c_int32(evt.union.mi.mouseData).value))
        return count

    up = kp.inject_target(
        "action:scroll_up",
        platform="win32",
        desktop_check=lambda: True,
        get_async_key_state=lambda vk: 0,
        send_input_fn=fake_send,
    )
    down = kp.inject_target(
        "action:scroll_down",
        platform="win32",
        desktop_check=lambda: True,
        get_async_key_state=lambda vk: 0,
        send_input_fn=fake_send,
    )
    assert up.ok and down.ok
    assert captured == [
        (kp.INPUT_MOUSE, kp.MOUSEEVENTF_WHEEL, 600),
        (kp.INPUT_MOUSE, kp.MOUSEEVENTF_WHEEL, -600),
    ]


def test_linux_x11_injection_and_wayland_guard(monkeypatch):
    from utils import hotkeys

    calls = []
    sending = threading.Event()
    observed_sending_during_call = []

    class FakePyAutoGui:
        @staticmethod
        def hotkey(*keys):
            observed_sending_during_call.append(sending.is_set())
            calls.append(("hotkey", keys))

        @staticmethod
        def scroll(ticks):
            observed_sending_during_call.append(sending.is_set())
            calls.append(("scroll", ticks))

    monkeypatch.setattr(hotkeys, "ensure_desktop_automation_supported", lambda: None)
    r1 = kp.inject_target("ctrl+shift+space", platform="linux", sending_event=sending, pyautogui_module=FakePyAutoGui)
    r2 = kp.inject_target("action:scroll_up", platform="linux", sending_event=sending, pyautogui_module=FakePyAutoGui)
    r3 = kp.inject_target("action:scroll_down", platform="linux", sending_event=sending, pyautogui_module=FakePyAutoGui)
    assert r1.ok and r2.ok and r3.ok
    assert calls == [
        ("hotkey", ("ctrl", "shift", "space")),
        ("scroll", 5),
        ("scroll", -5),
    ]
    assert observed_sending_during_call == [True, True, True]
    assert not sending.is_set()

    # Wayland fails closed
    def block_wayland():
        raise hotkeys.DesktopSessionError("Wayland unsupported")

    monkeypatch.setattr(hotkeys, "ensure_desktop_automation_supported", block_wayland)
    blocked = kp.inject_target("ctrl+c", platform="linux", sending_event=sending, pyautogui_module=FakePyAutoGui)
    assert blocked.ok is False and blocked.reason == "unsupported_session"


def test_internal_action_dispatch_delegates_to_handler():
    handled = []
    res = kp.inject_target("action:agent_bar", action_handler=lambda aid: handled.append(aid) or True)
    assert res.ok is True and res.reason == "action_dispatched"
    assert handled == ["action:agent_bar"]

    missing = kp.inject_target("action:stop_agent", action_handler=None)
    assert missing.ok is False and missing.reason == "no_action_handler"


@pytest.mark.parametrize("target", ["ctrl+v", "action:scroll_down"])
def test_recheck_after_physical_modifiers_release_prevents_late_dispatch(target):
    if sys.platform != "win32":
        pytest.skip("Native Windows input packet construction")
    valid = iter([True, False])
    result = kp.inject_target(
        target, platform="win32", desktop_check=lambda: True,
        valid=lambda: next(valid), get_async_key_state=lambda vk: 0,
        send_input_fn=lambda *_: pytest.fail("sent to a new window"),
        scan_and_flags_fn=lambda vk: (vk, 0))
    assert not result.ok and "Focus" in result.reason


def test_v0161_prompt_macro_validation_dry_run_and_safe_dispatch(monkeypatch):
    # 1. Validation, canonical normalization, and display label truncation
    ok = kp.validate_target("prompt:  Maximize   the video that is playing  ")
    assert ok.valid is True
    assert ok.target_type == "prompt"
    assert ok.canonical == "prompt:Maximize the video that is playing"
    assert ok.label == "Ask: Maximize the video that is playing"
    assert kp.normalize_target("PROMPT: Explain this screen") == "prompt:Explain this screen"

    long_text = "A" * 60
    long_ok = kp.validate_target("prompt:" + long_text)
    assert long_ok.valid is True and long_ok.label.startswith("Ask: ") and long_ok.label.endswith("…")

    assert kp.validate_target("prompt:   ").valid is False
    assert kp.validate_target("prompt:" + ("x" * 301)).valid is False
    assert kp.validate_target("prompt:hello\x00world").valid is False

    # 2. Persisted setting schema & UI dict serialization
    entry = kp.normalize_key_phrase_entry({
        "phrase": "Big screen",
        "target": "prompt:Maximize the video that is playing",
        "aliases": ["full video"],
        "enabled": True,
    })
    assert kp.is_valid_key_phrases_setting([entry]) is True
    ui = kp.entry_to_ui_dict(entry)
    assert ui["targetType"] == "prompt"
    assert ui["target"] == "prompt:Maximize the video that is playing"
    assert ui["targetLabel"].startswith("Ask: ")

    # 3. Live Dry-Run Tester matches with ZERO side effects
    hit = kp.explain_match("big screen", [entry], match_mode="balanced")
    assert hit.matched is True and hit.target_type == "prompt"
    assert "Ask: Maximize" in hit.summary

    # 4. inject_target routes prompt: strictly through action_handler (never OS keys!)
    dispatched = []
    res = kp.inject_target(
        entry["target"],
        action_handler=lambda canonical: dispatched.append(canonical) or True,
        send_input_fn=lambda *_: pytest.fail("prompt target must never send OS keys"),
    )
    assert res.ok is True and res.reason == "prompt_dispatched" and res.target_type == "prompt"
    assert dispatched == ["prompt:Maximize the video that is playing"]

    # 5. system._handle_key_phrase_internal_action guards busy/disabled and dispatches cleanly
    from types import SimpleNamespace
    from utils import system

    enqueued = []
    monkeypatch.setattr(system, "client_enabled", True)
    monkeypatch.setattr(system, "enqueue_management_task", lambda fn, *a: enqueued.append((fn, a)))
    fake_cmds = SimpleNamespace(busy=lambda: False)
    monkeypatch.setattr(system, "commands", fake_cmds)
    from utils import gui as gui_mod
    monkeypatch.setattr(gui_mod, "_handle_key_phrase_action", lambda aid: True, raising=False)

    assert system._handle_key_phrase_internal_action("prompt:Summarize this page") is True
    assert len(enqueued) == 1 and enqueued[0][1] == ("prompt:Summarize this page",)

    # Refuses cleanly while commands is busy or client disabled
    monkeypatch.setattr(system, "commands", SimpleNamespace(busy=lambda: True))
    assert system._handle_key_phrase_internal_action("prompt:Summarize this page") is False
    monkeypatch.setattr(system, "commands", fake_cmds)
    monkeypatch.setattr(system, "client_enabled", False)
    assert system._handle_key_phrase_internal_action("prompt:Summarize this page") is False
