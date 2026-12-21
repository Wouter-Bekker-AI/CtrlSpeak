"""Closed English grammar for push-to-command. Never interpret dictation as actions."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from pathlib import Path

from utils.request_control import request_control
from utils.transcription_backend import ApiTranscriptionClient, get_runtime_backend_config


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


def recognize(path: Path, cancel, host) -> tuple[str, str]:
    config = get_runtime_backend_config()
    with request_control(cancel):
        if config.backend == "api":
            scoped = replace(config, provider_strategy="ubuntu-gpu-only",
                             gpu_cleanup_enabled=False, gpu_cleanup_preserve_formatting=False,
                             feedback_capture_method="disabled")
            client = ApiTranscriptionClient(scoped, timeout_seconds=12, openai_api_key="")
            result = client.transcribe(path)
            if (result.metadata or {}).get("provider_used") != "ubuntu-gpu-large-v3-turbo":
                raise Unavailable("Could not verify the GPU provider. No action taken.")
            return result.raw_text or "", "Ubuntu GPU"
        if config.backend != "bundled" or host.settings.get("mode") != "client_server":
            raise Unavailable("Use embedded local Whisper or configure a GPU gateway.")
        from utils.models import transcribe_local
        return transcribe_local(str(path), play_feedback=False) or "", "Local Whisper"
