from __future__ import annotations

import json
import stat

import pytest

from utils import config_paths

pytestmark = pytest.mark.core_headless


def test_get_config_dir_creates_expected_structure(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    # Reload so the helper reads the new environment variable without leaking
    # the fixture-wide isolation performed in conftest.
    import importlib

    importlib.reload(config_paths)

    config_dir = config_paths.get_config_dir()
    expected = config_home / "CtrlSpeak"
    assert config_dir == expected
    for subdir in ("models", "cuda", "temp", config_paths.LOG_DIR_NAME):
        assert (config_dir / subdir).exists()


def test_linux_config_dir_falls_back_to_home_dot_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config_paths.sys, "platform", "linux")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(config_paths.Path, "home", lambda: tmp_path)

    assert config_paths.get_config_dir() == tmp_path / ".config" / "CtrlSpeak"


def test_settings_round_trip(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib

    importlib.reload(config_paths)

    loaded = config_paths.load_settings()
    assert loaded["model_name"] == config_paths.DEFAULT_SETTINGS["model_name"]
    assert loaded["allowed_output_languages"] == []

    with config_paths.settings_lock:
        config_paths.settings["unit_test_marker"] = "ok"
    assert config_paths.save_settings() is True

    reloaded = config_paths.load_settings()
    assert reloaded["unit_test_marker"] == "ok"

    settings_file = config_paths.get_config_file_path()
    assert settings_file.exists()
    assert "unit_test_marker" in settings_file.read_text(encoding="utf-8")
    if not config_paths.sys.platform.startswith("win"):
        assert stat.S_IMODE(settings_file.stat().st_mode) == 0o600


def test_v04_settings_migration_salvages_valid_fields(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib

    importlib.reload(config_paths)
    settings_file = config_paths.get_config_file_path()
    settings_file.write_text(
        json.dumps(
            {
                "mode": "client_server",
                "device_preference": "cuda",
                "model_name": "large-v3",
                "transcription_backend": "api",
                "api_url": "http://192.168.1.22:8765",
                "api_token": "keep-this-secret",
                "show_whats_new_on_update": "not-a-boolean",
                "future_field": {"preserve": True},
            }
        ),
        encoding="utf-8",
    )

    loaded = config_paths.load_settings()

    assert loaded["settings_schema_version"] == config_paths.SETTINGS_SCHEMA_VERSION
    assert loaded["mode"] == "client_server"
    assert loaded["device_preference"] == "cuda"
    assert loaded["model_name"] == "large-v3"
    assert loaded["transcription_backend"] == "api"
    assert loaded["api_url"] == "http://192.168.1.22:8765"
    assert loaded["api_token"] == "keep-this-secret"
    assert loaded["show_whats_new_on_update"] is True
    assert loaded["allowed_output_languages"] == []
    assert loaded["future_field"] == {"preserve": True}

    backups = list(settings_file.parent.glob("settings.pre-migration-v2.*.json"))
    assert len(backups) == 1
    original = json.loads(backups[0].read_text(encoding="utf-8"))
    assert original["api_token"] == "keep-this-secret"
    migrated = json.loads(settings_file.read_text(encoding="utf-8"))
    assert migrated["api_token"] == "keep-this-secret"
    assert migrated["show_whats_new_on_update"] is True


def test_corrupt_settings_are_backed_up_before_defaults_are_written(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib

    importlib.reload(config_paths)
    settings_file = config_paths.get_config_file_path()
    settings_file.write_text("{definitely not json", encoding="utf-8")

    loaded = config_paths.load_settings()

    assert loaded["settings_schema_version"] == config_paths.SETTINGS_SCHEMA_VERSION
    assert loaded["transcription_backend"] == "bundled"
    backups = list(settings_file.parent.glob("settings.pre-migration-v2.*.json"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{definitely not json"
    assert json.loads(settings_file.read_text(encoding="utf-8"))["model_name"] == "small"


def test_settings_persistence_failure_is_returned_to_the_caller(monkeypatch):
    monkeypatch.setattr(config_paths, "get_config_file_path", lambda: object())

    assert config_paths.save_settings() is False


def test_create_and_cleanup_recording_file(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib

    importlib.reload(config_paths)

    file_path = config_paths.create_recording_file_path()
    assert file_path.parent == config_paths.get_temp_dir()
    file_path.write_bytes(b"WAV")
    assert file_path.exists()
    config_paths.cleanup_recording_file(file_path)
    assert not file_path.exists()


def test_stale_recording_cleanup_is_bounded_to_generated_temp_wavs(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib

    importlib.reload(config_paths)
    temp_dir = config_paths.get_temp_dir()
    stale_one = temp_dir / "recording-first.wav"
    stale_two = temp_dir / "recording-second.wav"
    unrelated_wav = temp_dir / "keep-me.wav"
    unrelated_text = temp_dir / "recording-not-a-wav.txt"
    for path in (stale_one, stale_two, unrelated_wav, unrelated_text):
        path.write_bytes(b"temporary")

    assert config_paths.cleanup_stale_recordings() == 2
    assert not stale_one.exists()
    assert not stale_two.exists()
    assert unrelated_wav.exists()
    assert unrelated_text.exists()


def test_desktop_agent_settings_defaults_round_trip_and_strict_validation(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib

    importlib.reload(config_paths)

    # Backwards-compatible v4 file missing new desktop-agent settings gets safe defaults
    settings_file = config_paths.get_config_file_path()
    settings_file.write_text(
        json.dumps({"settings_schema_version": 4, "model_name": "small"}),
        encoding="utf-8",
    )
    loaded = config_paths.load_settings()
    assert loaded["task_provider"] == ""
    assert loaded["task_model"] == "gpt-6.1-terra"
    assert loaded["agent_bar_hotkey"] == "ctrl+space"
    assert loaded["assistant_auto_enable"] is True
    assert loaded["assistant_autonomous_tasks"] is True
    assert loaded["assistant_start_listening"] is True
    assert loaded["assistant_approval_mode"] == "dangerous"
    assert loaded["assistant_gemini_scope"] == "desktop"

    # Valid values persist and reload cleanly
    with config_paths.settings_lock:
        config_paths.settings["task_provider"] = "openai"
        config_paths.settings["task_model"] = "gpt-6.3-astra"
        config_paths.settings["agent_bar_hotkey"] = "alt+space"
        config_paths.settings["assistant_auto_enable"] = False
        config_paths.settings["assistant_autonomous_tasks"] = False
        config_paths.settings["assistant_start_listening"] = False
        config_paths.settings["assistant_approval_mode"] = "none"
        config_paths.settings["assistant_gemini_scope"] = "window"
    assert config_paths.save_settings() is True

    reloaded = config_paths.load_settings()
    assert reloaded["task_provider"] == "openai"
    assert reloaded["task_model"] == "gpt-6.3-astra"
    assert reloaded["agent_bar_hotkey"] == "alt+space"
    assert reloaded["assistant_auto_enable"] is False
    assert reloaded["assistant_autonomous_tasks"] is False
    assert reloaded["assistant_start_listening"] is False
    assert reloaded["assistant_approval_mode"] == "none"
    assert reloaded["assistant_gemini_scope"] == "window"

    # Invalid values fall back independently to safe defaults without corrupting valid keys
    settings_file.write_text(
        json.dumps(
            {
                "settings_schema_version": 4,
                "model_name": "large-v3",
                "task_provider": "invalid-provider",
                "task_model": "gpt-999",
                "agent_bar_hotkey": "ctrl_r",
                "assistant_auto_enable": "yes",
                "assistant_autonomous_tasks": "no",
                "assistant_start_listening": 1,
                "assistant_approval_mode": "yolo",
                "assistant_gemini_scope": "invalid",
            }
        ),
        encoding="utf-8",
    )
    salvaged = config_paths.load_settings()
    assert salvaged["model_name"] == "large-v3"
    assert salvaged["task_provider"] == ""
    assert salvaged["task_model"] == "gpt-6.1-terra"
    assert salvaged["agent_bar_hotkey"] == "ctrl+space"
    assert salvaged["assistant_auto_enable"] is True
    assert salvaged["assistant_autonomous_tasks"] is True
    assert salvaged["assistant_start_listening"] is True
    assert salvaged["assistant_approval_mode"] == "dangerous"
    assert salvaged["assistant_gemini_scope"] == "desktop"


def test_key_phrases_settings_defaults_round_trip_and_strict_validation(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib

    importlib.reload(config_paths)

    # Backwards-compatible v4 file missing key_phrases_* keys gets defaults + 8 starter presets
    settings_file = config_paths.get_config_file_path()
    settings_file.write_text(
        json.dumps({"settings_schema_version": 4, "model_name": "small"}),
        encoding="utf-8",
    )
    loaded = config_paths.load_settings()
    assert loaded["key_phrases_enabled"] is True
    assert loaded["key_phrases_pause_playback"] is False
    assert loaded["key_phrases_in_dictation"] is True
    assert loaded["key_phrases_match_mode"] == "balanced"
    assert loaded["key_phrases_route"] == "ubuntu-gpu-openai"
    assert loaded["key_phrases_feedback"] == "tick"
    assert loaded["key_phrases_sensitivity"] == "balanced"
    assert len(loaded["key_phrases"]) == 9
    by_phrase = {row["phrase"]: row["target"] for row in loaded["key_phrases"]}
    assert by_phrase["Hey assistant"] == "action:agent_listen"
    assert by_phrase["Scroll up"] == "action:scroll_up"
    assert by_phrase["Scroll down"] == "action:scroll_down"

    # Valid updates round-trip cleanly
    custom = [
        {
            "id": "custom_1",
            "phrase": "Open bar",
            "target": "action:agent_bar",
            "aliases": ["Agent bar"],
            "enabled": True,
            "single_word_fuzzy": False,
        }
    ]
    with config_paths.settings_lock:
        config_paths.settings["key_phrases_enabled"] = True
        config_paths.settings["key_phrases_pause_playback"] = True
        config_paths.settings["key_phrases_in_dictation"] = False
        config_paths.settings["key_phrases_match_mode"] = "strict"
        config_paths.settings["key_phrases_route"] = "private-lan-free"
        config_paths.settings["key_phrases_feedback"] = "silent"
        config_paths.settings["key_phrases_sensitivity"] = "strict_noisy"
        config_paths.settings["key_phrases"] = custom
    assert config_paths.save_settings() is True

    reloaded = config_paths.load_settings()
    assert reloaded["key_phrases_enabled"] is True
    assert reloaded["key_phrases_pause_playback"] is True
    assert reloaded["key_phrases_in_dictation"] is False
    assert reloaded["key_phrases_match_mode"] == "strict"
    assert reloaded["key_phrases_route"] == "private-lan-free"
    assert reloaded["key_phrases_feedback"] == "silent"
    assert reloaded["key_phrases_sensitivity"] == "strict_noisy"
    assert reloaded["key_phrases"] == custom

    # Invalid values salvage independently to safe defaults
    settings_file.write_text(
        json.dumps(
            {
                "settings_schema_version": 4,
                "model_name": "large-v3",
                "key_phrases_enabled": "yes",
                "key_phrases_in_dictation": 1,
                "key_phrases_match_mode": "wildcard",
                "key_phrases_route": "unknown-route",
                "key_phrases_feedback": "flash",
                "key_phrases_sensitivity": "extreme",
                "key_phrases": [{"id": "bad", "phrase": "Boom", "target": "ctrl+alt+delete"}],
            }
        ),
        encoding="utf-8",
    )
    salvaged = config_paths.load_settings()
    assert salvaged["model_name"] == "large-v3"
    assert salvaged["key_phrases_enabled"] is True
    assert salvaged["key_phrases_in_dictation"] is True
    assert salvaged["key_phrases_match_mode"] == "balanced"
    assert salvaged["key_phrases_route"] == "ubuntu-gpu-openai"
    assert salvaged["key_phrases_feedback"] == "tick"
    assert salvaged["key_phrases_sensitivity"] == "balanced"
    assert len(salvaged["key_phrases"]) == 9


def test_agent_routing_settings_defaults_round_trip_and_billing_salvage(tmp_path, monkeypatch):
    config_home = tmp_path / "cfg"
    config_home.mkdir()
    if config_paths.sys.platform.startswith("win"):
        monkeypatch.setenv("APPDATA", str(config_home))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    import importlib
    importlib.reload(config_paths)

    # Defaults keep paid routes strictly disabled & STT settings untouched
    loaded = config_paths.load_settings()
    routing = loaded["agent_routing"]
    assert routing["mode"] == "auto"
    assert routing["route_order"] == ["openai_sub", "antigravity_sub", "gemini_free", "gemini_paid", "openai_paid"]
    assert routing["routes"]["gemini_paid"]["enabled"] is False
    assert routing["routes"]["gemini_paid"]["paid_opt_in"] is False
    assert routing["routes"]["openai_paid"]["enabled"] is False
    assert routing["routes"]["openai_paid"]["allow_paid_fallback"] is False

    # Valid opted-in paid config & custom route order persist cleanly alongside STT settings
    routing["route_order"] = ["gemini_free", "openai_sub", "antigravity_sub", "gemini_paid", "openai_paid"]
    routing["routes"]["openai_paid"]["paid_opt_in"] = True
    routing["routes"]["openai_paid"]["enabled"] = True
    routing["routes"]["openai_paid"]["allow_paid_fallback"] = True
    routing["routes"]["openai_paid"]["promo_credit_usd"] = 15.0
    routing["routes"]["openai_paid"]["promo_expiry"] = "2027-03-01"
    routing["routes"]["openai_paid"]["spending_limit_usd"] = 8.0
    with config_paths.settings_lock:
        config_paths.settings["agent_routing"] = routing
        config_paths.settings["transcription_backend"] = "api"
    assert config_paths.save_settings() is True

    reloaded = config_paths.load_settings()
    assert reloaded["transcription_backend"] == "api"
    assert reloaded["agent_routing"]["route_order"][0] == "gemini_free"
    assert reloaded["agent_routing"]["routes"]["openai_paid"]["promo_credit_usd"] == 15.0

    # Tampered/partial settings cannot force paid route enabled without paid_opt_in=True
    settings_file = config_paths.get_config_file_path()
    settings_file.write_text(
        json.dumps({
            "settings_schema_version": 4,
            "model_name": "large-v3",
            "agent_routing": {
                "mode": "auto",
                "route_order": ["antigravity_sub"],
                "routes": {
                    "openai_paid": {"enabled": True, "paid_opt_in": False, "allow_paid_fallback": True},
                    "gemini_free": {"model": "gemini-3.5-flash"},
                },
            },
        }),
        encoding="utf-8",
    )
    salvaged = config_paths.load_settings()
    assert salvaged["model_name"] == "large-v3"
    assert salvaged["agent_routing"]["route_order"][0] == "antigravity_sub"
    assert len(salvaged["agent_routing"]["route_order"]) == 5
    assert salvaged["agent_routing"]["routes"]["gemini_free"]["model"] == "gemini-3.5-flash"
    assert salvaged["agent_routing"]["routes"]["openai_paid"]["enabled"] is False
    assert salvaged["agent_routing"]["routes"]["openai_paid"]["allow_paid_fallback"] is False
