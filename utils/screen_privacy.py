"""Privacy rules shared by desktop observations, targeting and in-memory context."""
from __future__ import annotations

import re

# A browser or a tool window can expose a vault without the vault's process name.
# Match both. These patterns supplement the native IsPassword field check.
PROTECTED = re.compile(
    r"\b(1password|bitwarden|keepass(?:xc)?|lastpass|dashlane|proton ?pass|"
    r"nordpass|roboform|enpass|keeper|credential manager|windows security|"
    r"credentials|password manager|regedit|registry editor|run as administrator|"
    r"windows script host|wscript|cscript)\b", re.I,
)
# Only mask high-confidence credentials. A generic mention of an API key
# (e.g. "Where can I set an API key?") must remain useful.
_TOKEN = re.compile(
    r"\bhttps?://[^\s/@?#\"'<>]+@[^\s/\"'<>]+"
    r"|[?&](?:access_token|refresh_token|id_token|token|sig|signature|auth|api[_-]?key)=[^&\s\"'<>]+"
    r"|(?<![\w-])(?:sk-(?:proj-|svcacct-)?[\w-]{18,}|AIza[\w-]{30,}|"
    r"gh[pousr]_[\w]{26,}|github_pat_[\w]{24,}|"
    r"Bearer\s+[\w./+=-]{16,})(?![\w-])"
    r"|(?:password|passcode|api[_ -]?key|access[_ -]?token|client[_ -]?secret)"
    r"\s*[:=]\s*(?:\"[^\"\r\n]+\"|'[^'\r\n]+'|[^\s,;]+)",
    re.I,
)


def protected(app, title=""):
    return bool(PROTECTED.search(app or "") or PROTECTED.search(title or ""))


def private_target(target, rows):
    if not target or protected(target.app):
        return True
    return any((row.target.hwnd, row.target.pid) == (target.hwnd, target.pid)
               and protected(row.target.app, row.title) for row in rows)


def scrub(value):
    """Scrub strings before JSON encoding or retention. Never mutate the source."""
    if isinstance(value, str):
        return _TOKEN.sub("[credential hidden]", value)
    if isinstance(value, (tuple, list)):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value
