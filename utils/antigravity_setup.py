"""Install the official portable Windows x64 CLI without invoking a shell or editing PATH."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import requests

from utils import command_planner

# Portable Google.AntigravityCLI x64, 1.6.1. Update URL and digest together from
# microsoft/winget-pkgs manifests/g/Google/AntigravityCLI/1.6.1.
_URL = "https://storage.googleapis.com/antigravity-public/antigravity-cli/1.6.1-5833254750781440/windows-x64/cli_windows_x64.exe"
_SHA256 = "d198efc2f2b164e5f8662646967354df2ff73f7d36180ff4d5d9833a2190060b"
_MAX_BYTES = 512 * 1024 * 1024


class SetupError(Exception):
    """Only fixed, user-facing messages. Never expose server responses to QML."""


def _download(output, progress):
    digest = hashlib.sha256()
    size = 0
    # Limit connection and socket inactivity only. Slow transfers can run to completion.
    with requests.get(_URL, stream=True, allow_redirects=False, timeout=(10, 30)) as response:
        if response.status_code != 200:
            raise SetupError("Google’s CLI download is unavailable. Try again or use Installation help.")
        for block in response.iter_content(1024 * 1024):
            size += len(block)
            if size > _MAX_BYTES:
                raise SetupError("The CLI download exceeded the 512 MiB size limit. Nothing was installed.")
            output.write(block)
            digest.update(block)
            progress(size)
    if digest.hexdigest() != _SHA256:
        raise SetupError("The CLI download failed verification. Nothing was installed. Try again.")


def install(progress):
    if sys.platform != "win32":
        raise SetupError("CLI setup requires Windows.")
    current = command_planner.executable()
    if current:
        return current
    target = command_planner.windows_cli_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(target):
            raise SetupError("An existing agy.exe could not be used. Check the file and choose Rescan.")
        with tempfile.TemporaryDirectory(prefix=".ctrlspeak-", dir=target.parent) as folder:
            candidate = Path(folder) / "agy.exe"
            with candidate.open("xb") as output:
                _download(output, progress)
            # On Windows rename is atomic on the same volume and refuses to
            # replace a file created concurrently by another installer.
            candidate.rename(target)
    except requests.RequestException:
        raise SetupError("Could not download the CLI from Google. Check your connection and retry.") from None
    except OSError:
        raise SetupError("Could not install agy.exe. Check free space and access to Local AppData, then retry.") from None
    return str(target.resolve())


def connect(path, *, setup, interactive, report):
    """Return a verified CLI path. Only an explicit signed-out status starts browser login."""
    if setup and not path:
        path = install(lambda count: report(f"Downloading Antigravity CLI… {count / 1048576:.0f} of 310 MiB"))
    if not interactive:
        report("Checking Google sign-in…")
        try:
            return command_planner.login(path, False)
        except command_planner.LoginRequired:
            if not setup:
                raise SetupError("You’re signed out. Select Set up CLI to sign in.") from None
    report("Finish Google sign-in in your browser. CtrlSpeak will check it automatically.")
    return command_planner.login(path, True)
