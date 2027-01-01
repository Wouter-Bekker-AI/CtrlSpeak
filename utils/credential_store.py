"""OS-backed storage for user-owned CtrlSpeak credentials.

OpenAI and Gemini keys are never written to ``settings.json``.  On Windows they are kept
in the current user's Windows Credential Manager vault.  Other platforms stay
session-only until an equivalent native secret-store backend is implemented.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import threading
from ctypes import wintypes
from typing import Protocol


DECISION_CREDENTIAL_TARGET = "CtrlSpeak/Gemini/Decision2"
OPENAI_CREDENTIAL_TARGET = "CtrlSpeak/OpenAI/APIKey"
AGENT_GEMINI_FREE_TARGET = "CtrlSpeak/Agent/GeminiFree/APIKey"
GEMINI_PLAN_TARGET = "CtrlSpeak/Agent/GeminiFree/ConfirmedProject"
AGENT_GEMINI_PAID_TARGET = "CtrlSpeak/Agent/GeminiPaid/APIKey"
AGENT_OPENAI_PAID_TARGET = "CtrlSpeak/Agent/OpenAIPaid/APIKey"
AGENT_CREDENTIAL_TARGETS = {
    "gemini_free": AGENT_GEMINI_FREE_TARGET,
    "gemini_paid": AGENT_GEMINI_PAID_TARGET,
    "openai_paid": AGENT_OPENAI_PAID_TARGET,
}
_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168
_MAX_CREDENTIAL_BYTES = 2560


class CredentialStorageError(RuntimeError):
    """A native credential-store operation failed without exposing the secret."""


class _CredentialBackend(Protocol):
    def read(self, target: str) -> str | None: ...
    def write(self, target: str, value: str) -> None: ...
    def delete(self, target: str) -> None: ...


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


class _WindowsCredentialBackend:
    def __init__(self) -> None:
        try:
            self._advapi32 = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
        except (AttributeError, OSError) as exc:
            raise CredentialStorageError("Windows Credential Manager is unavailable") from exc

        self._cred_write = self._advapi32.CredWriteW
        self._cred_write.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
        self._cred_write.restype = wintypes.BOOL

        self._cred_read = self._advapi32.CredReadW
        self._cred_read.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
        ]
        self._cred_read.restype = wintypes.BOOL

        self._cred_delete = self._advapi32.CredDeleteW
        self._cred_delete.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        self._cred_delete.restype = wintypes.BOOL

        self._cred_free = self._advapi32.CredFree
        self._cred_free.argtypes = [ctypes.c_void_p]
        self._cred_free.restype = None

    @staticmethod
    def _raise(operation: str) -> None:
        error_code = ctypes.get_last_error()
        raise CredentialStorageError(
            f"Windows Credential Manager could not {operation} the CtrlSpeak credential "
            f"(Windows error {error_code})"
        )

    def read(self, target: str) -> str | None:
        pointer = ctypes.POINTER(_CREDENTIALW)()
        if not self._cred_read(target, _CRED_TYPE_GENERIC, 0, ctypes.byref(pointer)):
            if ctypes.get_last_error() == _ERROR_NOT_FOUND:
                return None
            self._raise("read")
        try:
            credential = pointer.contents
            raw = ctypes.string_at(credential.CredentialBlob, credential.CredentialBlobSize)
            return raw.decode("utf-8").strip() or None
        except (UnicodeDecodeError, ValueError) as exc:
            raise CredentialStorageError(
                "The stored CtrlSpeak credential is unreadable; forget and replace it"
            ) from exc
        finally:
            self._cred_free(pointer)

    def write(self, target: str, value: str) -> None:
        encoded = value.encode("utf-8")
        if not encoded or len(encoded) > _MAX_CREDENTIAL_BYTES:
            raise CredentialStorageError("The credential has an invalid size")
        blob = (ctypes.c_ubyte * len(encoded)).from_buffer_copy(encoded)
        credential = _CREDENTIALW()
        credential.Type = _CRED_TYPE_GENERIC
        credential.TargetName = target
        credential.CredentialBlobSize = len(encoded)
        credential.CredentialBlob = ctypes.cast(blob, ctypes.POINTER(ctypes.c_ubyte))
        credential.Persist = _CRED_PERSIST_LOCAL_MACHINE
        credential.UserName = "CtrlSpeak"
        if not self._cred_write(ctypes.byref(credential), 0):
            self._raise("save")

    def delete(self, target: str) -> None:
        if self._cred_delete(target, _CRED_TYPE_GENERIC, 0):
            return
        if ctypes.get_last_error() != _ERROR_NOT_FOUND:
            self._raise("delete")


_backend: _CredentialBackend | None = None
_backend_initialized = False
_session_agent_lock = threading.Lock()
_session_agent_keys: dict[str, str] = {}


def _get_backend() -> _CredentialBackend | None:
    global _backend, _backend_initialized
    if not _backend_initialized:
        _backend_initialized = True
        if sys.platform.startswith("win"):
            _backend = _WindowsCredentialBackend()
    return _backend


def secure_storage_available() -> bool:
    try:
        return _get_backend() is not None
    except CredentialStorageError:
        return False


def load_openai_api_key() -> str | None:
    backend = _get_backend()
    return backend.read(OPENAI_CREDENTIAL_TARGET) if backend is not None else None


def save_openai_api_key(value: str) -> None:
    normalized = value.strip()
    if not normalized:
        raise CredentialStorageError("The OpenAI API key cannot be empty")
    backend = _get_backend()
    if backend is None:
        raise CredentialStorageError("Secure credential storage is unavailable on this platform")
    backend.write(OPENAI_CREDENTIAL_TARGET, normalized)


def delete_openai_api_key() -> None:
    backend = _get_backend()
    if backend is not None:
        backend.delete(OPENAI_CREDENTIAL_TARGET)


def _decision_backend() -> _CredentialBackend:
    backend = _get_backend()
    if backend is None:
        raise CredentialStorageError("Windows Credential Manager is unavailable.")
    return backend


def load_decision() -> tuple[str, int] | None:
    raw = _decision_backend().read(DECISION_CREDENTIAL_TARGET)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
        key, cap = data["key"], data["cap"]
        if not isinstance(key, str) or not key or type(cap) is not int:
            raise ValueError
        return key, cap
    except (KeyError, TypeError, ValueError, RecursionError):
        raise CredentialStorageError("Unreadable Decision 2 key. Forget and replace it.") from None


def save_decision(key: str, cap: int) -> None:
    # One atomic credential. Session permissions never go into the vault.
    if not key.strip() or type(cap) is not int:
        raise CredentialStorageError("Invalid Decision 2 credential.")
    _decision_backend().write(DECISION_CREDENTIAL_TARGET, json.dumps(dict(key=key, cap=cap)))


def delete_decision() -> None:
    _decision_backend().delete(DECISION_CREDENTIAL_TARGET)


def validate_agent_api_key(route_id: str, value: str) -> str:
    """Validate API key shape and block cross-provider mistakes (never logs key)."""
    if route_id not in AGENT_CREDENTIAL_TARGETS:
        raise CredentialStorageError("This route does not store an API key.")
    normalized = str(value or "").strip()
    if not normalized or len(normalized) > 512 or any(not ch.isprintable() for ch in normalized):
        raise CredentialStorageError("Enter a valid printable API key.")
    if route_id in ("gemini_free", "gemini_paid") and normalized.startswith("sk-"):
        raise CredentialStorageError("That looks like an OpenAI key (sk-...). Save a Google Gemini API key here.")
    if route_id == "openai_paid" and normalized.startswith(("AIza", "AQ.")):
        raise CredentialStorageError("That looks like a Google Gemini key. Save an OpenAI API key here.")
    return normalized


def load_agent_api_key(route_id: str) -> str | None:
    """Load an independent Desktop Agent API key without ever falling back to STT."""
    target = AGENT_CREDENTIAL_TARGETS.get(route_id)
    if not target:
        return None
    backend = _get_backend()
    if backend is not None:
        return backend.read(target)
    with _session_agent_lock:
        return _session_agent_keys.get(route_id)


def save_agent_api_key(route_id: str, value: str) -> None:
    """Save an independent Desktop Agent API key into Windows Credential Manager (or session fallback)."""
    normalized = validate_agent_api_key(route_id, value)
    target = AGENT_CREDENTIAL_TARGETS[route_id]
    backend = _get_backend()
    if backend is not None:
        backend.write(target, normalized)
    else:
        with _session_agent_lock:
            _session_agent_keys[route_id] = normalized


def delete_agent_api_key(route_id: str) -> None:
    target = AGENT_CREDENTIAL_TARGETS.get(route_id)
    if not target:
        return
    backend = _get_backend()
    if backend is not None:
        backend.delete(target)
    if route_id == "gemini_free":
        set_gemini_free_confirmation("", False)
    with _session_agent_lock:
        _session_agent_keys.pop(route_id, None)


def set_gemini_free_confirmation(key: str, confirmed: bool) -> None:
    """Remember a user's AI Studio plan check for this key, never as a provider assertion."""
    if confirmed and not key:
        raise CredentialStorageError("Save a Gemini key first.")
    if confirmed and key == load_agent_api_key("gemini_paid"):
        raise CredentialStorageError("This key is also saved for Gemini Paid. Use a separate Free Tier project.")
    marker = hashlib.sha256(key.encode()).hexdigest() if confirmed else ""
    backend = _get_backend()
    if backend is not None:
        if confirmed:
            backend.write(GEMINI_PLAN_TARGET, marker)
        else:
            backend.delete(GEMINI_PLAN_TARGET)
    else:
        with _session_agent_lock:
            _session_agent_keys[GEMINI_PLAN_TARGET] = marker


def gemini_free_confirmed(key: str) -> bool:
    if not key:
        return False
    try:
        backend = _get_backend()
        if backend is not None:
            marker = backend.read(GEMINI_PLAN_TARGET)
        else:
            with _session_agent_lock:
                marker = _session_agent_keys.get(GEMINI_PLAN_TARGET)
        return marker == hashlib.sha256(key.encode()).hexdigest() and key != load_agent_api_key("gemini_paid")
    except CredentialStorageError:
        return False


def has_agent_api_key(route_id: str) -> bool:
    try:
        return bool(load_agent_api_key(route_id))
    except CredentialStorageError:
        return False


def copy_stt_openai_key_to_agent() -> bool:
    """Explicit user-triggered copy from Dictation STT OpenAI key to the Agent Paid OpenAI slot."""
    source = load_openai_api_key()
    if not source:
        try:
            from utils.transcription_backend import get_session_openai_api_key
            source = get_session_openai_api_key()
        except Exception:
            source = None
    if not source or not str(source).strip():
        return False
    save_agent_api_key("openai_paid", str(source).strip())
    return True


def import_legacy_gemini_key_to_agent(route_id: str) -> bool:
    """Explicit user-triggered import from legacy Decision 2 Gemini key into Free or Paid Gemini slot."""
    if route_id not in ("gemini_free", "gemini_paid"):
        raise CredentialStorageError("Choose Gemini Free or Gemini Paid to import the legacy Gemini key.")
    saved = load_decision()
    if not saved or not saved[0]:
        return False
    save_agent_api_key(route_id, saved[0])
    return True
