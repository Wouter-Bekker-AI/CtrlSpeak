from __future__ import annotations

import json

import pytest

from utils import config_paths, credential_store
from utils.transcription_backend import (
    forget_openai_api_key,
    get_session_openai_api_key,
    initialize_openai_api_key_from_secure_storage,
    persist_openai_api_key,
)


pytestmark = pytest.mark.core_headless


class FakeCredentialBackend:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def read(self, target: str) -> str | None:
        return self.values.get(target)

    def write(self, target: str, value: str) -> None:
        self.values[target] = value

    def delete(self, target: str) -> None:
        self.values.pop(target, None)


def _install_fake_backend(monkeypatch) -> FakeCredentialBackend:
    backend = FakeCredentialBackend()
    monkeypatch.setattr(credential_store, "_backend", backend)
    monkeypatch.setattr(credential_store, "_backend_initialized", True)
    return backend


def test_openai_key_round_trips_through_native_store_without_settings(monkeypatch) -> None:
    backend = _install_fake_backend(monkeypatch)

    persist_openai_api_key("  project-secret  ", remember=True)
    assert get_session_openai_api_key() == "project-secret"
    assert backend.values[credential_store.OPENAI_CREDENTIAL_TARGET] == "project-secret"

    config_path = config_paths.get_config_file_path()
    if config_path.exists():
        persisted = config_path.read_text("utf-8")
        assert "project-secret" not in persisted
        assert "openai_api_key" not in json.loads(persisted)

    persist_openai_api_key(None, remember=False)
    assert get_session_openai_api_key() is None
    assert backend.values == {}


def test_saved_openai_key_loads_on_startup_and_can_be_forgotten(monkeypatch) -> None:
    backend = _install_fake_backend(monkeypatch)
    backend.values[credential_store.OPENAI_CREDENTIAL_TARGET] = "saved-secret"

    assert initialize_openai_api_key_from_secure_storage() is True
    assert get_session_openai_api_key() == "saved-secret"

    forget_openai_api_key()
    assert get_session_openai_api_key() is None
    assert backend.values == {}


def test_agent_credentials_are_isolated_prefix_validated_and_explicitly_copyable(monkeypatch) -> None:

    backend = _install_fake_backend(monkeypatch)

    # 1. STT OpenAI key and legacy Decision 2 key stay 100% separate from Desktop Agent slots
    credential_store.save_openai_api_key("sk-stt-only-secret")
    credential_store.save_decision("AIza-legacy-decision-secret", 5)
    assert credential_store.load_agent_api_key("openai_paid") is None
    assert credential_store.load_agent_api_key("gemini_free") is None
    assert credential_store.load_agent_api_key("gemini_paid") is None

    # 2. Prefix validation prevents cross-provider paste mistakes
    with pytest.raises(credential_store.CredentialStorageError, match="OpenAI"):
        credential_store.save_agent_api_key("gemini_free", "sk-wrong-slot")
    with pytest.raises(credential_store.CredentialStorageError, match="OpenAI"):
        credential_store.save_agent_api_key("gemini_paid", "sk-wrong-slot")
    with pytest.raises(credential_store.CredentialStorageError, match="Gemini"):
        credential_store.save_agent_api_key("openai_paid", "AIza-wrong-slot")
    with pytest.raises(credential_store.CredentialStorageError, match="Gemini"):
        credential_store.save_agent_api_key("openai_paid", "AQ.wrong-slot")

    # 3. Independent Free vs Paid Gemini keys & Dedicated OpenAI Paid key
    credential_store.save_agent_api_key("gemini_free", "AIza-free-key")
    credential_store.save_agent_api_key("gemini_paid", "AIza-paid-key")
    credential_store.save_agent_api_key("openai_paid", "sk-agent-paid-key")
    assert backend.values[credential_store.AGENT_GEMINI_FREE_TARGET] == "AIza-free-key"
    assert backend.values[credential_store.AGENT_GEMINI_PAID_TARGET] == "AIza-paid-key"
    assert backend.values[credential_store.AGENT_OPENAI_PAID_TARGET] == "sk-agent-paid-key"
    assert credential_store.load_openai_api_key() == "sk-stt-only-secret"

    # 4. Explicit copy / import helpers work ONLY when invoked by user
    credential_store.delete_agent_api_key("openai_paid")
    assert credential_store.load_agent_api_key("openai_paid") is None
    assert credential_store.copy_stt_openai_key_to_agent() is True
    assert credential_store.load_agent_api_key("openai_paid") == "sk-stt-only-secret"

    credential_store.delete_agent_api_key("gemini_free")
    assert credential_store.import_legacy_gemini_key_to_agent("gemini_free") is True
    assert credential_store.load_agent_api_key("gemini_free") == "AIza-legacy-decision-secret"

    # 5. Non-Windows fallback keeps agent keys session-only in memory without crashing
    monkeypatch.setattr(credential_store, "_backend", None)
    monkeypatch.setattr(credential_store, "_backend_initialized", True)
    credential_store.save_agent_api_key("gemini_free", "AIza-linux-session-key")
    assert credential_store.load_agent_api_key("gemini_free") == "AIza-linux-session-key"
    credential_store.delete_agent_api_key("gemini_free")
    assert credential_store.load_agent_api_key("gemini_free") is None


def test_free_plan_confirmation_is_per_key_and_never_in_settings(monkeypatch):
    vault = _install_fake_backend(monkeypatch)
    key = "AIza-first-project"
    credential_store.save_agent_api_key("gemini_free", key)
    assert not credential_store.gemini_free_confirmed(key)
    credential_store.set_gemini_free_confirmation(key, True)
    assert key not in vault.values[credential_store.GEMINI_PLAN_TARGET]
    assert credential_store.gemini_free_confirmed(credential_store.load_agent_api_key("gemini_free"))
    assert not credential_store.gemini_free_confirmed("another-project")
    credential_store.save_agent_api_key("gemini_paid", key)
    assert not credential_store.gemini_free_confirmed(key)
    with pytest.raises(credential_store.CredentialStorageError, match="separate"):
        credential_store.set_gemini_free_confirmation(key, True)
    credential_store.delete_agent_api_key("gemini_free")
    assert credential_store.GEMINI_PLAN_TARGET not in vault.values
