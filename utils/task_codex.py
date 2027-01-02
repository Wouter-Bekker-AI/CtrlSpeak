"""Read-only, no-tools vision planner backed by the user's OpenAI Subscription (Codex CLI).

Never reads or forwards any ``*_API_KEY`` environment variable so subscription
usage cannot silently spill into OpenAI API billing. Enforces read-only sandboxing
with shell/apps/multi-agent/web-search disabled and rejects any JSONL tool event.
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from utils import task_openai
from utils.agent_routing import default_model_for, supported_model_ids
from utils.command_intents import Unavailable
from utils.route_health import ProviderError, classify_codex_error

_PACE_JPEG = {
    "quick": (72, 2),
    "balanced": (78, 2),
    "precise": (86, 0),
}
_PACE_EFFORT = {
    "quick": "none",
    "balanced": "low",
    "precise": "medium",
}
_UNSUPPORTED_EFFORTS: dict[str, set[str]] = {}
_EFFORT_LOCK = threading.Lock()
_SCHEMA_LOCK = threading.Lock()
_SCHEMA_DIR: Path | None = None
_SCHEMA_PATH: Path | None = None
_SCHEMA_JSON = json.dumps(task_openai.RESPONSE_SCHEMA)


def _cleanup_schema_dir() -> None:
    global _SCHEMA_DIR, _SCHEMA_PATH
    with _SCHEMA_LOCK:
        folder = _SCHEMA_DIR
        _SCHEMA_DIR = None
        _SCHEMA_PATH = None
    if folder is not None:
        shutil.rmtree(folder, ignore_errors=True)


atexit.register(_cleanup_schema_dir)


def _cached_schema_path() -> Path:
    """Reuse one static JSON schema file per process instead of rewriting every turn."""
    global _SCHEMA_DIR, _SCHEMA_PATH
    with _SCHEMA_LOCK:
        if _SCHEMA_PATH is not None and _SCHEMA_PATH.is_file():
            return _SCHEMA_PATH
        folder = Path(tempfile.mkdtemp(prefix="ctrlspeak-codex-schema-"))
        schema_path = folder / "schema.json"
        schema_path.write_text(_SCHEMA_JSON, encoding="utf-8")
        _SCHEMA_DIR = folder
        _SCHEMA_PATH = schema_path
        return schema_path

_FORBIDDEN_ITEM_TYPES = frozenset({
    "command_execution",
    "mcp_tool_call",
    "file_change",
    "web_search",
    "local_shell_call",
    "function_call",
    "shell_call",
})
_ENV_ALLOWLIST = frozenset({
    "HOME", "PATH", "USERPROFILE", "SYSTEMROOT", "WINDIR", "TEMP", "TMP",
    "APPDATA", "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMDATA", "LANG", "USERNAME",
    "HOMEDRIVE", "HOMEPATH", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
    "DISPLAY", "WAYLAND_DISPLAY", "CODEX_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR",
})


def _windows_candidate_folders() -> list[Path]:
    folders: list[Path] = []
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    if not local.is_absolute():
        local = Path.home() / "AppData" / "Local"
    codex_bin_root = local / "OpenAI" / "Codex" / "bin"
    try:
        if codex_bin_root.is_dir():
            # Prefer newest version subdirectory first.
            subdirs = [p for p in codex_bin_root.iterdir() if p.is_dir()]
            subdirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            folders.extend(subdirs)
            folders.append(codex_bin_root)
    except OSError:
        pass
    appdata = Path(os.environ.get("APPDATA", ""))
    if appdata.is_absolute():
        folders.append(appdata / "npm")
    folders.append(Path.home() / ".codex" / "packages" / "standalone" / "current" / "bin")
    folders.append(Path.home() / ".local" / "bin")
    return folders


def executable() -> str:
    """Locate the installed Codex CLI executable without using CWD or shell shims."""
    windows = sys.platform == "win32"
    name = "codex.exe" if windows else "codex"
    folders: list[Path] = []
    if windows:
        folders.extend(_windows_candidate_folders())
    else:
        folders.append(Path.home() / ".codex" / "packages" / "standalone" / "current" / "bin")
        folders.append(Path.home() / ".local" / "bin")
    folders.extend(Path(entry.strip('"')) for entry in os.get_exec_path() if entry.strip('"'))
    try:
        cwd = Path.cwd().resolve()
    except OSError:
        cwd = None
    seen: set[Path] = set()
    for folder in folders:
        if not folder.is_absolute():
            continue
        try:
            resolved_dir = folder.resolve()
        except OSError:
            continue
        if resolved_dir in seen or (cwd is not None and resolved_dir == cwd):
            continue
        seen.add(resolved_dir)
        candidate = resolved_dir / name
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = candidate.resolve(strict=True)
                if cwd is None or resolved.parent != cwd:
                    return str(resolved)
        except (OSError, RuntimeError, ValueError):
            continue
    return ""


def _env() -> dict[str, str]:
    """Minimal safe child environment with ALL API keys stripped."""
    out: dict[str, str] = {}
    for k, v in os.environ.items():
        up = k.upper()
        if up.endswith("_API_KEY") or up in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
            continue
        if up in _ENV_ALLOWLIST:
            out[k] = v
    return out


def _run_subprocess(
    binary: str,
    args: list[str],
    cwd: str,
    valid,
    timeout: float,
    stdin_bytes: bytes = b"",
) -> tuple[int, bytes, bytes]:
    if not binary or not valid():
        raise ProviderError("openai_sub", "unavailable", "Codex CLI unavailable.")
    try:
        with subprocess.Popen(
            [binary, *args],
            cwd=cwd,
            env=_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            deadline = time.monotonic() + timeout
            payload: bytes | None = stdin_bytes
            try:
                while valid() and time.monotonic() < deadline:
                    try:
                        out, err = proc.communicate(payload, timeout=0.2)
                        return int(proc.returncode or 0), out[:1_048_576], err[:65_536]
                    except subprocess.TimeoutExpired:
                        payload = None
                if not valid():
                    raise Unavailable("Task interrupted.")
                raise ProviderError(
                    "openai_sub",
                    "rate_limited",
                    "OpenAI Subscription (Codex) timed out.",
                    retry_after_s=30.0,
                )
            finally:
                if proc.poll() is None:
                    proc.kill()
                    try:
                        proc.communicate(timeout=2)
                    except (OSError, subprocess.SubprocessError):
                        pass
    except (Unavailable, ProviderError):
        raise
    except (OSError, subprocess.SubprocessError):
        raise ProviderError("openai_sub", "unavailable", "Could not launch Codex CLI.") from None


def login_status(binary: str | None = None, *, timeout: float = 6.0, runner=None) -> tuple[bool, str]:
    """Check whether Codex CLI is signed in with a ChatGPT subscription (never exposes tokens)."""
    exe = binary if binary is not None else executable()
    if not exe:
        return False, "Codex CLI not found."
    exec_fn = runner or _run_subprocess
    try:
        with tempfile.TemporaryDirectory(prefix="ctrlspeak-codex-status-", ignore_cleanup_errors=True) as folder:
            rc, out, err = exec_fn(exe, ["login", "status"], folder, lambda: True, timeout, b"")
    except (ProviderError, Unavailable, OSError):
        return False, "Could not query Codex CLI login status."
    text = (out + b"\n" + err).decode("utf-8", errors="replace").strip()
    low = text.casefold()
    if rc == 0 and ("logged in" in low or "chatgpt" in low):
        if "api key" in low and "chatgpt" not in low:
            return False, "Codex CLI is using an API key instead of ChatGPT subscription."
        return True, "Signed in with ChatGPT subscription"
    return False, "Not signed in to Codex CLI (run `codex login`)."


def normalize_model(model: str | None) -> str:
    value = str(model or "").strip()
    if value in supported_model_ids("openai_sub"):
        return value
    return default_model_for("openai_sub")


def _inspect_jsonl_events(stdout_bytes: bytes) -> tuple[dict[str, int], str]:
    """Audit Codex `--json` output, rejecting any tool/shell/file/web_search execution."""
    usage = {"input_tokens": 0, "output_tokens": 0}
    last_error = ""
    for raw_line in stdout_bytes.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        ev_type = str(event.get("type") or "").strip().lower()
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        item_type = str(item.get("type") or "").strip().lower()
        if ev_type in _FORBIDDEN_ITEM_TYPES or item_type in _FORBIDDEN_ITEM_TYPES:
            raise ProviderError(
                "openai_sub",
                "invalid_response",
                "Blocked unexpected tool call from Codex planner. Nothing proposed.",
                failover_allowed=False,
            )
        if ev_type in ("error", "turn.failed"):
            msg = event.get("message") or (event.get("error") or {}).get("message") if isinstance(event.get("error"), dict) else event.get("message")
            if isinstance(msg, str) and msg.strip():
                last_error = msg.strip()[:300]
        ev_usage = event.get("usage")
        if isinstance(ev_usage, dict):
            in_tok = ev_usage.get("input_tokens")
            out_tok = ev_usage.get("output_tokens")
            if isinstance(in_tok, int) and in_tok >= 0:
                usage["input_tokens"] = max(usage["input_tokens"], in_tok)
            if isinstance(out_tok, int) and out_tok >= 0:
                usage["output_tokens"] = max(usage["output_tokens"], out_tok)
    return usage, last_error


def _is_unsupported_effort_error(detail: str) -> bool:
    low = str(detail or "").casefold()
    return (
        ("effort" in low or "minimal" in low or "none" in low)
        and any(tok in low for tok in ("invalid", "unsupported", "unknown", "not supported", "expected", "possible values"))
    )


def _jpeg_params_for_pace(pace: str) -> tuple[int, int]:
    return _PACE_JPEG.get(str(pace or "balanced").strip().lower(), _PACE_JPEG["balanced"])


def _effort_for_pace(chosen_model: str, pace: str) -> str:
    desired = _PACE_EFFORT.get(str(pace or "balanced").strip().lower(), "low")
    if desired in ("none", "minimal"):
        with _EFFORT_LOCK:
            if desired in _UNSUPPORTED_EFFORTS.get(chosen_model, ()):
                return "low"
    return desired


def next_action(
    binary: str,
    model: str,
    context: str,
    frame: Any,
    valid,
    *,
    pace: str = "balanced",
    runner=None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Run one strictly read-only, no-tools vision planning turn via Codex CLI."""
    if not binary:
        raise ProviderError("openai_sub", "unavailable", "Codex CLI is not installed.")
    if not valid():
        raise Unavailable("Task interrupted.")
    chosen_model = normalize_model(model)
    exec_fn = runner or _run_subprocess
    quality, subsampling = _jpeg_params_for_pace(pace)
    schema_path = _cached_schema_path()

    with tempfile.TemporaryDirectory(prefix="ctrlspeak-codex-", ignore_cleanup_errors=True) as folder:
        tmp = Path(folder)
        out_path = tmp / "out.json"

        frame_path: Path | None = None
        if frame is not None:
            from utils.freefall.gate import encode_jpeg
            frame_path = tmp / "frame.jpg"
            frame_path.write_bytes(encode_jpeg(frame, quality=quality, subsampling=subsampling))

        prompt = (
            task_openai.OPENAI_INSTRUCTIONS
            + "\n\nCURRENT OBSERVATION JSON:\n"
            + context
            + "\n"
        ).encode("utf-8")

        effort = _effort_for_pace(chosen_model, pace)
        for attempt in range(2):
            if out_path.exists():
                try:
                    out_path.unlink()
                except OSError:
                    pass
            args = [
                "exec",
                "-m", chosen_model,
                "--effort", effort,
            ]
            if frame_path is not None:
                args.extend(["-i", str(frame_path)])
            args.extend([
                "--sandbox", "read-only",
                "-c", 'approval_policy="never"',
                "--web-search", "disabled",
                "--no-read-memories",
                "--no-subagents",
                "--ephemeral",
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--ignore-rules",
                "--disable", "shell_tool",
                "--disable", "apps",
                "--disable", "multi_agent",
                "--disable", "sleep_tool",
                "-c", 'model_provider="openai"',
                "--output-schema", str(schema_path),
                "-o", str(out_path),
                "--json",
                "--color", "never",
                "-",
            ])

            rc, stdout_bytes, stderr_bytes = exec_fn(binary, args, str(tmp), valid, 45.0, prompt)
            if not valid():
                raise Unavailable("Task interrupted.")

            usage, event_err = _inspect_jsonl_events(stdout_bytes)
            if rc != 0:
                err_text = event_err or stderr_bytes.decode("utf-8", errors="replace").strip()
                if attempt == 0 and effort in ("none", "minimal") and _is_unsupported_effort_error(err_text):
                    with _EFFORT_LOCK:
                        _UNSUPPORTED_EFFORTS.setdefault(chosen_model, set()).add(effort)
                    effort = "low"
                    continue
                raise classify_codex_error(rc, err_text)
            break

        if not out_path.is_file():
            err_text = event_err or stderr_bytes.decode("utf-8", errors="replace").strip()
            if err_text:
                raise classify_codex_error(rc or 1, err_text)
            raise ProviderError("openai_sub", "unavailable", "Codex CLI returned no structured output.")

        try:
            raw_text = out_path.read_text(encoding="utf-8")
            if len(raw_text) > 262_144:
                raise ValueError("Response too large")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Expected JSON object")
            return parsed, usage
        except (OSError, ValueError) as exc:
            raise ProviderError("openai_sub", "unavailable", "Unrecognized JSON output from Codex CLI.") from exc
