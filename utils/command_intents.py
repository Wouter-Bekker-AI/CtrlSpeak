"""Closed English grammar for push-to-command. Never interpret dictation as actions."""
from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import re
from pathlib import Path

from utils.request_control import request_control
from utils.transcription_backend import (
    ApiBackendError, ApiTranscriptionClient, get_runtime_backend_config,
    get_session_openai_api_key, route_providers,
)


@dataclass(frozen=True)
class Intent:
    action: str
    label: str = ""

    @property
    def title(self):
        return ("Highlight “" + self.label + "”" if self.label else self.action.capitalize())


# No substring matching, fuzzy completion, generated keys, or replay.
_PATTERNS = {
    "scroll down": r"scroll down(?: a (?:bit|little))?",
    "scroll up": r"scroll up(?: a (?:bit|little))?",
    "next tab": r"(?:(?:switch|move|go) to (?:the )?)?next tab",
    "previous tab": r"(?:(?:switch|move|go) to (?:the )?)?previous tab",
    "zoom in": r"zoom in",
    "zoom out": r"zoom out",
}
_PREFIX = re.compile(r"^(?:(?:can|would|could) you )?(?:please )?")
_CONTROL = re.compile(r"(?:highlight|point to|show me) (?:the )?([\w][\w &’'().+-]{0,63})")
_REJECT = re.compile(r"\b(?:never|not|no|don't|don’t|then|and|or|cancel|instead|except|without|stop)\b")


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def parse(text: str) -> Intent | None:
    if not isinstance(text, str) or len(text) > 120 or any(ord(c) < 32 for c in text):
        return None
    words = normalized(text).removesuffix(" please")
    words = _PREFIX.sub("", re.sub(r"[.!?]$", "", words)).removesuffix(" please")
    if _REJECT.search(words):
        return None
    for name, pattern in _PATTERNS.items():
        if re.fullmatch(pattern, words):
            return Intent(name)
    label = _CONTROL.fullmatch(words)
    if label:
        return Intent("highlight", label[1])
    return None


def preview(text):
    intent = parse(text)
    return intent.title if intent else "No match · Try one short command"


class Unavailable(Exception):
    """Safe text suitable for the status surface."""


def _apply_local_exact_override(raw_text: str) -> str:
    if not raw_text:
        return raw_text
    try:
        import sqlite3
        from utils import config_paths, local_corrections
        db = config_paths.get_config_dir() / local_corrections.LOCAL_CORRECTIONS_FILENAME
        if not db.is_file():
            return raw_text
        with sqlite3.connect(db) as conn:
            row = conn.execute(
                "SELECT corrected_text FROM local_exact_overrides WHERE raw_text = ?",
                (raw_text,),
            ).fetchone()
            if row and isinstance(row[0], str) and row[0].strip():
                return row[0]
    except Exception:
        pass
    return raw_text


logger = logging.getLogger(__name__)


def recognize(path: Path, cancel, host) -> tuple[str, str]:
    config = get_runtime_backend_config()
    cmds = getattr(host, "commands", None)
    assistant = getattr(cmds, "assistant", None)
    use_cleanup = bool(assistant and getattr(assistant, "enabled", False) and getattr(assistant, "tasks", False))
    with request_control(cancel):
        if config.backend == "api":
            # Submit once. The gateway owns the selected fallback order.
            allowed = route_providers(config.provider_strategy)
            if not allowed:
                raise Unavailable("Choose a supported provider in Routing and restart CtrlSpeak.")
            key = (get_session_openai_api_key() or "") if "openai-gpt-transcribe" in allowed else ""
            if config.provider_strategy == "openai-only" and not key:
                raise Unavailable("Add your OpenAI API key under System or change the route.")
            scoped = replace(
                config,
                gpu_cleanup_enabled=config.gpu_cleanup_enabled if use_cleanup else False,
                feedback_capture_method="disabled",
            )
            client = ApiTranscriptionClient(scoped, timeout_seconds=20, openai_api_key=key)
            try:
                result = client.transcribe(path)
            except ApiBackendError as exc:
                category = str(getattr(exc, "category", "") or "unknown")
                logger.warning("Command speech recognition failed: category=%s", category)
                errors = {
                    "empty_transcript": "No speech detected. Check your microphone and try again.",
                    "language_policy_violation": "Spoken language is outside your Allowed output languages in Routing.",
                    "openai_invalid_key": "Check your OpenAI API key under System.",
                    "openai_quota_exhausted": "OpenAI API quota exhausted. Check Routing.",
                    "openai_unavailable": "OpenAI speech service is temporarily unavailable.",
                    "gateway_auth_failed": "Gateway bearer token was rejected. Check Transcription settings.",
                    "gateway_busy": "Speech gateway is busy. Try again in a moment.",
                    "worker_unavailable": "GPU unavailable. Check your provider route.",
                    "worker_busy": "GPU worker is busy. Try again in a moment.",
                    "providers_exhausted": "No configured speech provider succeeded. Check Routing.",
                    "connection_failed": "Could not connect to the speech gateway. Check Transcription URL.",
                    "dns_failed": "Could not resolve the speech gateway host. Check Transcription URL.",
                    "invalid_route": "Selected speech route is not available on this gateway. Check Routing.",
                    "request_timeout": "Speech request timed out. Check Routing.",
                    "request_deadline_exceeded": "Speech request timed out. Check Routing.",
                    "worker_deadline_exceeded": "GPU worker timed out. Check Routing.",
                    "invalid_audio": "The gateway could not decode the recording. Check your microphone.",
                }
                raise Unavailable(errors.get(category, "Speech route unavailable. Check Routing.")) from None
            provider = (result.metadata or {}).get("provider_used")
            if provider == "nova-tiny-whisper":
                provider = "gateway-tiny"
            if provider not in allowed or (provider == "openai-gpt-transcribe" and not key):
                raise Unavailable("Unexpected speech provider. No action taken.")
            names = {"ubuntu-gpu-large-v3-turbo": "Ubuntu GPU", "openai-gpt-transcribe": "OpenAI",
                     "gateway-tiny": "Gateway Tiny"}
            spoken = (result.text or result.raw_text or "") if use_cleanup else (result.raw_text or "")
            return spoken, names[provider]
        if config.backend != "bundled" or host.settings.get("mode") != "client_server":
            raise Unavailable("Use embedded local Whisper or configure a speech gateway.")
        from utils.models import transcribe_local
        text = transcribe_local(str(path), play_feedback=False) or ""
        if use_cleanup:
            text = _apply_local_exact_override(text)
        return text, "Local Whisper"
