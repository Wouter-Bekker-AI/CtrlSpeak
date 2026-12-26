"""Selection and HTTP transport for CtrlSpeak transcription backends.

This module stays independent of the model and GUI modules so backend selection,
status text, and HTTP behavior remain straightforward to test headlessly.
"""
from __future__ import annotations

import os
import logging
import time
import threading
import uuid
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import quote, urlsplit, urlunsplit

from utils import config_paths
from utils.credential_store import (
    CredentialStorageError,
    delete_openai_api_key,
    load_openai_api_key,
    save_openai_api_key,
    secure_storage_available,
)
from utils.languages import language_policy_display, normalize_allowed_output_languages
from server.whisper_transcription.app.audio_transport import prepare_audio
from utils.request_control import current_request_control
from utils.cancellable_http import TransportFailure, post_audio


DEFAULT_API_URL = "http://127.0.0.1:8765"
CHAINS = {
    "ubuntu-gpu-preferred": ["ubuntu-gpu-large-v3-turbo", "openai-gpt-transcribe", "gateway-tiny"],
    "openai-preferred": ["openai-gpt-transcribe", "ubuntu-gpu-large-v3-turbo", "gateway-tiny"],
    "ubuntu-gpu-only": ["ubuntu-gpu-large-v3-turbo"],
    "openai-only": ["openai-gpt-transcribe"], "gateway-tiny-only": ["gateway-tiny"],
}

def route_providers(strategy):
    """Known gateway results for each preset, including older strategy names."""
    if strategy == "server-default":
        return set(CHAINS["ubuntu-gpu-preferred"])
    if strategy == "private-first":
        return {"ubuntu-gpu-large-v3-turbo", "gateway-tiny"}
    if strategy == "openai-then-local":
        return {"openai-gpt-transcribe", "gateway-tiny"}
    route = {"resilient-quality": "ubuntu-gpu-preferred", "local-fallback-only": "gateway-tiny-only"}
    return set(CHAINS.get(route.get(strategy, strategy), ()))


VALID_BACKENDS = {"bundled", "api"}
VALID_FEEDBACK_CAPTURE_METHODS = {"disabled", "active_field_on_enter"}
BACKEND_DISPLAY_NAMES = {
    "bundled": "Embedded / local",
    "api": "Remote API",
}


class ApiBackendError(RuntimeError):
    """An actionable failure returned by, or communicating with, the API backend."""

    def __init__(self, message: str, *, category: str = "invalid_response", retryable: bool = False):
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.request_id: str | None = None


class BackendPersistenceError(RuntimeError):
    """A validated backend configuration could not be persisted."""


class HttpSession(Protocol):
    def post(self, url: str, **kwargs: Any) -> Any: ...
    def get(self, url: str, **kwargs: Any) -> Any: ...
    def patch(self, url: str, **kwargs: Any) -> Any: ...
    def delete(self, url: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class BackendConfig:
    backend: str
    api_url: str
    api_token: str | None = dataclass_field(repr=False)
    feedback_capture_method: str
    allowed_output_languages: tuple[str, ...] = ()
    provider_strategy: str = "server-default"
    gpu_cleanup_enabled: bool = False
    gpu_cleanup_preserve_formatting: bool = False


@dataclass(frozen=True)
class FeedbackTarget:
    """Immutable route back to the backend that produced one transcription."""

    backend: str
    api_url: str | None = None
    api_token: str | None = dataclass_field(default=None, repr=False)


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    transcription_id: str | None = None
    raw_text: str | None = None
    corrected_text: str | None = None
    metadata: Mapping[str, Any] | None = None
    feedback_target: FeedbackTarget | None = None


_runtime_backend_config: BackendConfig | None = None
_session_openai_api_key: str | None = None


def set_session_openai_api_key(value: str | None) -> None:
    """Set the caller's OpenAI key in memory without writing it to settings."""
    global _session_openai_api_key
    _session_openai_api_key = value.strip() if value and value.strip() else None


def get_session_openai_api_key() -> str | None:
    return _session_openai_api_key


def initialize_openai_api_key_from_secure_storage() -> bool:
    """Load the user-scoped native credential once during application startup."""
    value = load_openai_api_key()
    set_session_openai_api_key(value)
    return bool(value)


def persist_openai_api_key(value: str | None, *, remember: bool) -> None:
    """Apply a key to this process and update native storage as requested."""
    normalized = value.strip() if value and value.strip() else None
    set_session_openai_api_key(normalized)
    if not secure_storage_available():
        if remember and normalized:
            raise CredentialStorageError(
                "Secure credential storage is unavailable on this platform"
            )
        return
    if remember and normalized:
        save_openai_api_key(normalized)
    else:
        delete_openai_api_key()


def forget_openai_api_key() -> None:
    set_session_openai_api_key(None)
    delete_openai_api_key()


def backend_display_name(backend: str) -> str:
    try:
        return BACKEND_DISPLAY_NAMES[backend]
    except KeyError as exc:
        raise ValueError(f"unknown transcription backend: {backend}") from exc


def backend_from_display_name(display_name: str) -> str:
    normalized = display_name.strip().casefold()
    for backend, label in BACKEND_DISPLAY_NAMES.items():
        if normalized == label.casefold():
            return backend
    raise ValueError(f"unknown transcription backend display name: {display_name}")


def _normalized_choice(value: object, valid: set[str], default: str) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in valid else default


def _validated_backend_choice(value: object, *, source: str) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(f"{source} must be 'bundled' or 'api'; received {value!r}")
    return normalized


def _normalized_capture_method(value: object) -> str:
    normalized = str(value or "").strip().lower()
    if normalized == "clipboard_on_enter":
        # Migrate the review-build setting to the automatic v0.3 workflow.
        return "active_field_on_enter"
    return normalized


def normalize_api_url(value: object) -> str:
    candidate = str(value or "").strip().rstrip("/")
    parsed = urlsplit(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("API URL must be an http:// or https:// URL with a host")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("API URL must not contain credentials, a query, or a fragment")
    try:
        hostname = parsed.hostname
        parsed.port
    except ValueError as exc:
        raise ValueError(f"API URL has an invalid host or port: {exc}") from exc
    if not hostname:
        raise ValueError("API URL must include a valid host")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


def get_backend_config(environ: Mapping[str, str] | None = None) -> BackendConfig:
    env = os.environ if environ is None else environ
    with config_paths.settings_lock:
        saved = dict(config_paths.settings)

    backend_from_environment = "CTRLSPEAK_BACKEND" in env
    backend = _validated_backend_choice(
        env.get("CTRLSPEAK_BACKEND", saved.get("transcription_backend")),
        source="CTRLSPEAK_BACKEND" if backend_from_environment else "transcription_backend setting",
    )
    token_value = env.get("CTRLSPEAK_API_TOKEN")
    if token_value is None:
        token_value = saved.get("api_token")
    api_token = str(token_value).strip() if token_value else None
    api_url = normalize_api_url(
        env.get("CTRLSPEAK_API_URL", saved.get("api_url", DEFAULT_API_URL))
    )
    feedback_capture_method = _normalized_choice(
        _normalized_capture_method(saved.get("feedback_capture_method")),
        VALID_FEEDBACK_CAPTURE_METHODS,
        "active_field_on_enter",
    )
    language_source = (
        env.get("CTRLSPEAK_OUTPUT_LANGUAGES")
        if "CTRLSPEAK_OUTPUT_LANGUAGES" in env
        else saved.get("allowed_output_languages", [])
    )
    allowed_output_languages = normalize_allowed_output_languages(
        language_source,
        source=(
            "CTRLSPEAK_OUTPUT_LANGUAGES"
            if "CTRLSPEAK_OUTPUT_LANGUAGES" in env
            else "allowed_output_languages setting"
        ),
    )
    provider_strategy = str(
        env.get(
            "CTRLSPEAK_PROVIDER_STRATEGY",
            saved.get("provider_strategy", "server-default"),
        )
        or "server-default"
    ).strip()
    if not provider_strategy:
        provider_strategy = "server-default"
    return BackendConfig(
        backend,
        api_url,
        api_token,
        feedback_capture_method,
        allowed_output_languages,
        provider_strategy,
        saved.get("gpu_cleanup_enabled") is True,
        saved.get("gpu_cleanup_preserve_formatting") is True,
    )


def activate_runtime_backend_config(config: BackendConfig | None = None) -> BackendConfig:
    """Pin backend routing for this process; later saved changes need a restart."""
    global _runtime_backend_config
    _runtime_backend_config = config or get_backend_config()
    return _runtime_backend_config


def get_runtime_backend_config() -> BackendConfig:
    """Return the startup-pinned backend, or current config before app startup."""
    return _runtime_backend_config or get_backend_config()


def save_backend_config(
    *,
    backend: str,
    api_url: str,
    api_token: str | None,
    feedback_capture_method: str,
    allowed_output_languages: object | None = None,
    provider_strategy: str = "server-default",
    gpu_cleanup_enabled: bool | None = None,
    gpu_cleanup_preserve_formatting: bool | None = None,
) -> BackendConfig:
    normalized_backend = _validated_backend_choice(backend, source="backend")
    normalized_capture = _normalized_choice(
        _normalized_capture_method(feedback_capture_method),
        VALID_FEEDBACK_CAPTURE_METHODS,
        "",
    )
    if not normalized_capture:
        raise ValueError(
            "feedback capture method must be 'disabled' or 'active_field_on_enter'"
        )
    normalized_token = api_token.strip() if api_token and api_token.strip() else None
    normalized_url = normalize_api_url(api_url)
    with config_paths.settings_lock:
        current_languages = config_paths.settings.get("allowed_output_languages", [])
        current_cleanup = config_paths.settings.get("gpu_cleanup_enabled", False)
        current_formatting = config_paths.settings.get("gpu_cleanup_preserve_formatting", False)
    cleanup = current_cleanup if gpu_cleanup_enabled is None else gpu_cleanup_enabled
    if not isinstance(cleanup, bool):
        raise ValueError("GPU cleanup must be true or false")
    formatting = current_formatting if gpu_cleanup_preserve_formatting is None else gpu_cleanup_preserve_formatting
    if not isinstance(formatting, bool):
        raise ValueError("Preserve formatting must be true or false")
    normalized_languages = normalize_allowed_output_languages(
        current_languages if allowed_output_languages is None else allowed_output_languages,
        source="allowed output languages",
    )
    normalized_strategy = str(provider_strategy or "server-default").strip()
    if not normalized_strategy:
        raise ValueError("provider strategy must be non-empty")
    with config_paths.settings_lock:
        previous = dict(config_paths.settings)
        config_paths.settings.update(
            transcription_backend=normalized_backend,
            api_url=normalized_url,
            api_token=normalized_token,
            feedback_capture_method=normalized_capture,
            allowed_output_languages=list(normalized_languages),
            provider_strategy=normalized_strategy,
            gpu_cleanup_enabled=cleanup,
            gpu_cleanup_preserve_formatting=formatting,
        )
    if not config_paths.save_settings():
        with config_paths.settings_lock:
            config_paths.settings.clear()
            config_paths.settings.update(previous)
        raise BackendPersistenceError(
            f"Backend settings could not be saved to {config_paths.get_config_file_path()}. "
            "Check that the CtrlSpeak configuration directory is writable and try again."
        )
    return BackendConfig(
        normalized_backend,
        normalized_url,
        normalized_token,
        normalized_capture,
        normalized_languages,
        normalized_strategy,
        cleanup,
        formatting,
    )


def get_backend_status(config: BackendConfig | None = None) -> str:
    current = config or get_backend_config()
    if current.feedback_capture_method == "active_field_on_enter":
        feedback = "automatic active-field capture on Enter"
    else:
        feedback = "disabled"
    languages = language_policy_display(current.allowed_output_languages)
    if current.backend == "bundled":
        return (
            f"Embedded / local · bundled CtrlSpeak model · feedback: {feedback} "
            f"· output languages: {languages}"
        )
    auth = "bearer token configured" if current.api_token else "no bearer token"
    return (
        f"API · {current.api_url} · {auth} · feedback: {feedback} "
        f"· output languages: {languages}"
    )


def uses_bundled_runtime(config: BackendConfig | None = None) -> bool:
    return (config or get_runtime_backend_config()).backend == "bundled"


def _transcription_http_error(status: int, payload: Mapping[str, Any]) -> ApiBackendError:
    """Closed error vocabulary; never echo untrusted response details or secrets."""
    detail = payload.get("detail")
    category = detail.get("category") if isinstance(detail, dict) else None
    labels = {
        "openai_invalid_key": "OpenAI rejected your API key.",
        "openai_quota_exhausted": "OpenAI credit or quota is exhausted.",
        "openai_unavailable": "OpenAI transcription is temporarily unavailable.",
        "providers_exhausted": "No selected transcription provider is available.",
        "worker_unavailable": "The Ubuntu GPU worker is unavailable.",
        "worker_busy": "The Ubuntu GPU worker is busy.",
        "local_busy": "The local fallback provider is busy.",
        "request_deadline_exceeded": "The gateway request reached its deadline. A manual retry may incur another provider charge.",
        "worker_deadline_exceeded": "The GPU worker reached its deadline. A manual retry may incur another provider charge.",
        "invalid_audio": "The gateway could not decode this recording.",
        "language_policy_violation": "The provider could not satisfy the output-language policy.",
        "invalid_route": "The selected provider route is not available on this gateway.",
    }
    if category in labels:
        return ApiBackendError(labels[category], category=category,
                               retryable=category not in {"language_policy_violation", "invalid_route", "invalid_audio"})
    if status in {401, 403}:
        return ApiBackendError("The gateway rejected its bearer token. Check gateway credentials (not your OpenAI key).",
                               category="gateway_auth_failed", retryable=True)
    if status == 429:
        return ApiBackendError("The gateway is busy or rate limited. Retry later.", category="gateway_busy", retryable=True)
    if status >= 500:
        return ApiBackendError("The gateway could not complete transcription. Check provider availability.",
                               category="providers_exhausted", retryable=True)
    return ApiBackendError(f"The gateway rejected the transcription request (HTTP {status}).",
                           category="invalid_request")


class ApiTranscriptionClient:
    def __init__(
        self,
        config: BackendConfig,
        *,
        session: HttpSession | None = None,
        timeout_seconds: float = 300.0,
        openai_api_key: str | None = None,
    ) -> None:
        self.config = config
        self._injected_session = session is not None
        if session is None:
            try:
                import requests
            except ImportError as exc:  # pragma: no cover - packaging/runtime guard
                raise RuntimeError("The requests package is required for API transcription mode") from exc
            session = requests.Session()
        self.session = session
        self.timeout_seconds = timeout_seconds
        supplied_key = openai_api_key if openai_api_key is not None else _session_openai_api_key
        self._openai_api_key = supplied_key.strip() if supplied_key else None

    def _headers(self) -> dict[str, str]:
        if not self.config.api_token:
            return {}
        return {"Authorization": f"Bearer {self.config.api_token}"}

    @staticmethod
    def _response_detail(response: Any) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("detail"):
                detail = payload["detail"]
                if isinstance(detail, dict):
                    message = str(detail.get("message") or detail.get("category") or detail)
                    action = detail.get("action")
                    return f"{message} {action}".strip() if action else message
                return str(detail)
        except Exception:
            pass
        return str(getattr(response, "text", ""))[:400].strip() or "no response detail"

    def _post(
        self,
        path: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._request_json(
            "post",
            path,
            extra_headers=extra_headers,
            **kwargs,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> Any:
        url = f"{self.config.api_url}{path}"
        headers = self._headers()
        headers.update(extra_headers or {})
        try:
            sender = getattr(self.session, method)
            response = sender(
                url,
                headers=headers,
                timeout=self.timeout_seconds,
                **kwargs,
            )
        except Exception as exc:
            raise ApiBackendError(
                f"Could not reach the configured Whisper API at {self.config.api_url}. "
                "Check the URL, service status, network, and bearer-token configuration. "
                f"{exc.__class__.__name__}: {exc}"
            ) from exc
        if response.status_code < 200 or response.status_code >= 300:
            detail = self._response_detail(response)
            raise ApiBackendError(f"Whisper API returned HTTP {response.status_code}: {detail}")
        return response

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        response = self._request(
            method,
            path,
            extra_headers=extra_headers,
            **kwargs,
        )
        try:
            payload = response.json()
        except Exception as exc:
            raise ApiBackendError("Whisper API returned an invalid JSON response") from exc
        if not isinstance(payload, dict):
            raise ApiBackendError("Whisper API returned a JSON response with the wrong shape")
        return payload

    @staticmethod
    def _correction_rule_id(rule_id: object) -> str:
        normalized = str(rule_id or "").strip()
        if not normalized:
            raise ValueError("correction rule id must be non-empty")
        return normalized

    @staticmethod
    def _validate_correction_rule(
        payload: Mapping[str, Any],
        *,
        expected_id: str | None = None,
        expected_values: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        rule_id = payload.get("id")
        source = payload.get("source_phrase")
        replacement = payload.get("replacement_phrase")
        if not isinstance(rule_id, str) or not rule_id:
            raise ApiBackendError("CtrlSpeak API did not return a correction-rule id")
        if not isinstance(source, str) or not isinstance(replacement, str):
            raise ApiBackendError("CtrlSpeak API returned an invalid correction rule")
        if expected_id is not None and rule_id != expected_id:
            raise ApiBackendError("CtrlSpeak API returned a mismatched correction rule")
        for key, expected in (expected_values or {}).items():
            if payload.get(key) != expected:
                raise ApiBackendError("CtrlSpeak API returned a mismatched correction rule")
        return dict(payload)

    def _require_remote_corrections(self) -> None:
        if self.config.backend != "api":
            raise ValueError("correction management requires the Remote API backend")

    def get_capabilities(self) -> dict[str, Any]:
        url = f"{self.config.api_url}/v1/capabilities"
        try:
            response = self.session.get(
                url,
                headers=self._headers(),
                timeout=min(self.timeout_seconds, 10.0),
            )
        except Exception as exc:
            raise ApiBackendError(
                f"Could not read capabilities from {self.config.api_url}: "
                f"{exc.__class__.__name__}: {exc}"
            ) from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise ApiBackendError(
                f"CtrlSpeak API returned HTTP {response.status_code}: "
                f"{self._response_detail(response)}"
            )
        try:
            payload = response.json()
        except Exception as exc:
            raise ApiBackendError("CtrlSpeak API returned invalid capability JSON") from exc
        if not isinstance(payload, dict):
            raise ApiBackendError("CtrlSpeak capability response has the wrong shape")
        if payload.get("accepts_client_transcriptions") is not True:
            raise ApiBackendError(
                "The configured endpoint is a worker, not a client-facing CtrlSpeak gateway"
            )
        return payload

    def create_correction(
        self,
        source_phrase: str,
        replacement_phrase: str,
        *,
        scope: str = "user",
    ) -> dict[str, Any]:
        """Create one explicit phrase correction on the configured gateway."""
        if self.config.backend != "api":
            raise ValueError("correction submission requires the Remote API backend")
        source = str(source_phrase).strip()
        replacement = str(replacement_phrase).strip()
        if not source:
            raise ValueError("the phrase to replace must be non-empty")
        if not replacement:
            raise ValueError("the replacement phrase must be non-empty")
        if source == replacement:
            raise ValueError("the replacement must differ from the original phrase")
        normalized_scope = str(scope).strip().casefold()
        if normalized_scope not in {"user", "global"}:
            raise ValueError("correction scope must be 'user' or 'global'")

        payload = self._post(
            "/v1/corrections",
            json={
                "source_phrase": source,
                "replacement_phrase": replacement,
                "enabled": True,
                "scope": normalized_scope,
            },
        )
        return self._validate_correction_rule(
            payload,
            expected_values={
                "source_phrase": source,
                "replacement_phrase": replacement,
            },
        )

    def list_corrections(
        self,
        *,
        enabled: bool | None = None,
        include_all: bool = False,
    ) -> list[dict[str, Any]]:
        """List correction rules visible to the authenticated gateway identity."""
        self._require_remote_corrections()
        if enabled is not None and not isinstance(enabled, bool):
            raise ValueError("enabled correction filter must be true, false, or omitted")
        if not isinstance(include_all, bool):
            raise ValueError("include_all correction filter must be true or false")
        params: dict[str, str] = {}
        if enabled is not None:
            params["enabled"] = str(enabled).lower()
        if include_all:
            params["include_all"] = "true"
        payload = self._request_json(
            "get",
            "/v1/corrections",
            **({"params": params} if params else {}),
        )
        items = payload.get("items")
        if not isinstance(items, list):
            raise ApiBackendError("CtrlSpeak API returned an invalid correction-rule list")
        rules: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                raise ApiBackendError("CtrlSpeak API returned an invalid correction-rule list")
            rules.append(self._validate_correction_rule(item))
        return rules

    def get_correction(self, rule_id: str) -> dict[str, Any]:
        """Read one correction rule by its opaque gateway identifier."""
        self._require_remote_corrections()
        normalized_id = self._correction_rule_id(rule_id)
        payload = self._request_json(
            "get",
            f"/v1/corrections/{quote(normalized_id, safe='')}",
        )
        return self._validate_correction_rule(payload, expected_id=normalized_id)

    def update_correction(
        self,
        rule_id: str,
        *,
        source_phrase: str | None = None,
        replacement_phrase: str | None = None,
        context_terms: list[str] | tuple[str, ...] | None = None,
        tags: list[str] | tuple[str, ...] | None = None,
        enabled: bool | None = None,
        priority: int | None = None,
        language_codes: object | None = None,
        send_as_keyword: bool | None = None,
    ) -> dict[str, Any]:
        """Patch supported mutable fields on one authenticated correction rule."""
        self._require_remote_corrections()
        normalized_id = self._correction_rule_id(rule_id)
        changes: dict[str, Any] = {}
        if source_phrase is not None:
            source = str(source_phrase).strip()
            if not source:
                raise ValueError("the phrase to replace must be non-empty")
            changes["source_phrase"] = source
        if replacement_phrase is not None:
            replacement = str(replacement_phrase).strip()
            if not replacement:
                raise ValueError("the replacement phrase must be non-empty")
            changes["replacement_phrase"] = replacement
        if (
            "source_phrase" in changes
            and "replacement_phrase" in changes
            and changes["source_phrase"] == changes["replacement_phrase"]
        ):
            raise ValueError("the replacement must differ from the original phrase")
        for field_name, values in (("context_terms", context_terms), ("tags", tags)):
            if values is None:
                continue
            if not isinstance(values, (list, tuple)) or not all(
                isinstance(item, str) for item in values
            ):
                raise ValueError(f"{field_name} must contain only strings")
            if len(values) > 50:
                raise ValueError(f"{field_name} supports at most 50 values")
            changes[field_name] = list(values)
        for field_name, value in (("enabled", enabled), ("send_as_keyword", send_as_keyword)):
            if value is None:
                continue
            if not isinstance(value, bool):
                raise ValueError(f"{field_name} must be true or false")
            changes[field_name] = value
        if priority is not None:
            if isinstance(priority, bool) or not isinstance(priority, int):
                raise ValueError("priority must be an integer")
            if not -1000 <= priority <= 1000:
                raise ValueError("priority must be between -1000 and 1000")
            changes["priority"] = priority
        if language_codes is not None:
            changes["language_codes"] = list(
                normalize_allowed_output_languages(
                    language_codes,
                    source="correction languages",
                )
            )
        if not changes:
            raise ValueError("provide at least one correction field to update")

        payload = self._request_json(
            "patch",
            f"/v1/corrections/{quote(normalized_id, safe='')}",
            json=changes,
        )
        return self._validate_correction_rule(
            payload,
            expected_id=normalized_id,
            expected_values=changes,
        )

    def delete_correction(self, rule_id: str) -> None:
        """Delete one correction rule visible to the authenticated identity."""
        self._require_remote_corrections()
        normalized_id = self._correction_rule_id(rule_id)
        self._request(
            "delete",
            f"/v1/corrections/{quote(normalized_id, safe='')}",
        )

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        path = Path(audio_path)
        control = current_request_control()
        cancel = control.cancel if control else threading.Event()
        progress = control.progress if control else None
        started = time.monotonic()
        timings = {}
        request_id = str(uuid.uuid4())
        try:
            if cancel.is_set():
                raise ApiBackendError("Transcription cancelled.", category="cancelled")
            if progress:
                progress("preparing")
            with prepare_audio(path, cancelled=cancel) as prepared, prepared.path.open("rb") as audio_file:
                transport_metadata = prepared.telemetry()
                logging.getLogger(__name__).info("Audio transport: %s", transport_metadata)
                request: dict[str, Any] = {
                    "files": {"audio": (prepared.filename, audio_file, prepared.content_type)},
                }
                request_data: dict[str, str] = {}
                if self.config.gpu_cleanup_enabled:
                    request_data["cleanup"] = "true"
                if self.config.allowed_output_languages:
                    request_data.update({
                        "allowed_languages": ",".join(self.config.allowed_output_languages),
                    })
                if self.config.provider_strategy != "server-default":
                    request_data["strategy"] = self.config.provider_strategy
                if request_data:
                    request["data"] = request_data
                secret_headers = (
                    {"X-CtrlSpeak-OpenAI-Key": self._openai_api_key}
                    if self._openai_api_key
                    else None
                )
                if self._injected_session:
                    payload = self._post("/v1/transcribe", extra_headers=secret_headers, **request)
                else:
                    headers = self._headers()
                    headers.update(secret_headers or {})
                    headers["X-CtrlSpeak-Request-ID"] = request_id
                    remaining = min(float(self.timeout_seconds), 180.0) - (time.monotonic() - started)
                    if remaining <= 0:
                        raise ApiBackendError("Audio preparation exceeded the request deadline.", category="request_timeout", retryable=True)
                    status, payload, timings = post_audio(
                        f"{self.config.api_url}/v1/transcribe", prepared.path,
                        filename=prepared.filename, content_type=prepared.content_type,
                        headers=headers, fields=request_data, cancel_check=cancel.is_set,
                        progress=progress, total_seconds=remaining,
                    )
                    if status < 200 or status >= 300:
                        raise _transcription_http_error(status, payload)
                if cancel.is_set():
                    raise ApiBackendError("Transcription cancelled.", category="cancelled")
        except TransportFailure as exc:
            error = ApiBackendError(str(exc), category=exc.category, retryable=exc.retryable)
            error.request_id = request_id
            logging.getLogger(__name__).warning("Transcription request failed: category=%s request_id=%s", error.category, request_id)
            raise error from exc
        except InterruptedError as exc:
            raise ApiBackendError("Transcription cancelled during audio preparation.", category="cancelled") from exc
        except ApiBackendError as exc:
            exc.request_id = request_id
            logging.getLogger(__name__).warning("Transcription request failed: category=%s request_id=%s", exc.category, request_id)
            raise
        except (OSError, ValueError) as exc:
            raise ApiBackendError(f"Unable to read audio file {path}: {exc}") from exc

        text = payload.get("text")
        transcription_id = payload.get("id")
        raw_text = payload.get("raw_text")
        if isinstance(text, str) and not text.strip():
            logging.getLogger(__name__).info(
                "Transcription returned empty text: category=empty_transcript request_id=%s",
                request_id,
            )
            raise ApiBackendError(
                "No speech was detected in the recording.",
                category="empty_transcript",
                retryable=False,
            )
        if not isinstance(text, str):
            logging.getLogger(__name__).warning(
                "Transcription response missing text field: category=invalid_response request_id=%s",
                request_id,
            )
            raise ApiBackendError("Whisper API response did not include non-empty corrected text")
        if not isinstance(transcription_id, str) or not transcription_id:
            logging.getLogger(__name__).warning(
                "Transcription response missing id: category=invalid_response request_id=%s",
                request_id,
            )
            raise ApiBackendError("Whisper API response did not include a transcription id")
        if not isinstance(raw_text, str):
            logging.getLogger(__name__).warning(
                "Transcription response missing raw_text: category=invalid_response request_id=%s",
                request_id,
            )
            raise ApiBackendError("Whisper API response did not include raw transcript metadata")
        response_language = str(payload.get("language") or "").strip().casefold()
        if (
            self.config.allowed_output_languages
            and response_language not in self.config.allowed_output_languages
        ):
            logging.getLogger(__name__).warning(
                "Transcription rejected by language allowlist: category=language_policy_violation request_id=%s",
                request_id,
            )
            raise ApiBackendError(
                "Whisper API returned a language outside the configured output-language allowlist",
                category="language_policy_violation",
                retryable=False,
            )
        selected_text = text
        cleanup_applied = False
        normalization = payload.get("normalization")
        if (self.config.gpu_cleanup_enabled and isinstance(normalization, dict)
                and normalization.get("requested") is True
                and normalization.get("applied") is True
                and normalization.get("status") == "applied"
                and normalization.get("device") == "cuda"
                and normalization.get("location") == "ubuntu-worker"
                and normalization.get("model") == "S1-mini by Superwhisper"
                and payload.get("provider_used") == "ubuntu-gpu-large-v3-turbo"
                and response_language == "en"):
            cleaned = payload.get("normalized_text")
            if isinstance(cleaned, str) and cleaned.strip() and len(cleaned) <= 12_000:
                selected_text = cleaned
                cleanup_applied = True
        result_metadata = dict(payload)
        # Correlate client/gateway logs without retaining any credential data.
        if not self._injected_session:
            result_metadata["request_id"] = request_id
        result_metadata["client_audio_transport"] = transport_metadata
        result_metadata["client_timings"] = {
            **timings, "preparation_ms": transport_metadata.get("preparation_ms", 0),
            "transcription_total_ms": round((time.monotonic() - started) * 1000, 2),
        }
        if isinstance(payload.get("routing_duration_ms"), (int, float)):
            result_metadata["client_timings"]["routing_ms"] = payload["routing_duration_ms"]
        if isinstance(normalization, dict) and isinstance(normalization.get("duration_ms"), (int, float)):
            result_metadata["client_timings"]["cleanup_ms"] = normalization["duration_ms"]
        result_metadata["client_cleanup_requested"] = self.config.gpu_cleanup_enabled
        result_metadata["client_cleanup_applied"] = cleanup_applied
        return TranscriptionResult(
            text=selected_text,
            transcription_id=transcription_id,
            raw_text=raw_text,
            corrected_text=text,
            metadata=result_metadata,
            feedback_target=FeedbackTarget(
                backend="api",
                api_url=self.config.api_url,
                api_token=self.config.api_token,
            ),
        )

    def submit_feedback(
        self,
        transcription_id: str,
        *,
        final_text: str,
        capture_method: str,
        client_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not transcription_id:
            raise ValueError("transcription_id is required")
        if not final_text.strip():
            raise ValueError("final_text must be non-empty")
        return self._post(
            f"/v1/transcriptions/{quote(transcription_id, safe='')}/feedback",
            json={
                "confirmed_text": final_text,
                "capture_method": capture_method,
                "client_metadata": dict(client_metadata or {}),
            },
        )


def transcribe_selected(
    audio_path: Path,
    *,
    config: BackendConfig,
    bundled_transcriber: Callable[[Path], str | None],
    api_client: ApiTranscriptionClient | None = None,
    local_correction_library: Any | None = None,
) -> TranscriptionResult | None:
    """Use only the explicitly selected backend; API failures never trigger fallback."""
    if config.backend == "api":
        return (api_client or ApiTranscriptionClient(config)).transcribe(audio_path)
    text = bundled_transcriber(audio_path)
    if not text:
        return None
    if local_correction_library is None:
        from utils.local_corrections import get_local_correction_library

        local_correction_library = get_local_correction_library()
    local_result = local_correction_library.record_transcription(
        text,
        metadata={"backend": "bundled"},
    )
    return TranscriptionResult(
        text=local_result.corrected_text,
        transcription_id=local_result.transcription_id,
        raw_text=local_result.raw_text,
        corrected_text=local_result.corrected_text,
        metadata={
            "backend": "bundled",
            "exact_override_id": local_result.exact_override_id,
        },
        feedback_target=FeedbackTarget(backend="bundled"),
    )
