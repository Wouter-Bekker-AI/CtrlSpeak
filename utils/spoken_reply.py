"""Speech output for the Agent Bar. Local Windows voices only, no speech service."""
from __future__ import annotations

import re
import subprocess
import sys
import threading
import time

from utils.freefall.draw import asks_for_secret, strip_links
from utils.screen_privacy import scrub


MAX_AUTOMATIC = 360
MAX_MANUAL = 1200
ECHO_TAIL = .55
_PRIVATE = re.compile(
    r"\b(?:pass(?:word|code)|pin|otp|(?:one[ -]time|security|verification|auth(?:entication)?) code|"
    r"secret|api[ _-]?key|private key|access token|recovery (?:code|phrase)|credit card|"
    r"credential hidden|cvv|social security|2fa|passphrase|login code)\b|(?:\d[ -]?){12,19}|"
    r"\bcode\s*(?:[:=]|is)?\s*\d{4,8}\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}|https?://|www\.|[<>]", re.I,
)


def speakable(text: str, *, automatic: bool) -> str:
    """Keep sensitive replies, URLs and markup out of speaker output."""
    if not isinstance(text, str) or len(text) > (MAX_AUTOMATIC if automatic else MAX_MANUAL):
        return ""
    if not text.strip() or scrub(text) != text or _PRIVATE.search(text) or asks_for_secret(text):
        return ""
    return " ".join(strip_links(text).split())


def _launch():
    if sys.platform != "win32":
        raise OSError("Local speech requires Windows")
    from utils.screen_windows import reader

    # No shell, profile, text argument, temporary audio or stdout containing user data.
    return subprocess.Popen([str(reader()), "speak"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


class LocalReader:
    """One disposable SAPI voice at a time. Callers never block on synthesis."""

    def __init__(self, host, *, clock=time.monotonic, launch=None):
        self._host = host
        self._clock = clock
        self._launch = launch or _launch
        self._lock = threading.RLock()
        self._token = None
        self._process = None
        self._quiet_until = 0.
        self._error = ""
        self.worker = None

    @property
    def active(self):
        with self._lock:
            return self._token is not None

    @property
    def guarded(self):
        with self._lock:
            return self._token is not None or self._clock() < self._quiet_until

    def wait_for_quiet(self, stop):
        """On the capture worker only. Release immediately on cancel or handoff."""
        with self._lock:
            if self._token is not None or stop.is_set():
                return False
            remaining = self._quiet_until - self._clock()
        if remaining > 0 and stop.wait(remaining):
            return False
        with self._lock:
            # A playback process that could not be stopped must not be transcribed.
            return (not stop.is_set() and not self.guarded
                    and (self.worker is None or not self.worker.is_alive()))

    @property
    def error(self):
        with self._lock:
            return self._error

    def speak(self, text, *, automatic=False):
        line = speakable(text, automatic=automatic)
        with self._lock:
            if self._token is not None:
                return False
            if not line:
                self._error = "" if automatic else "This reply is available as text only."
                return False
            self._error = ""
            token = self._token = object()
            self.worker = threading.Thread(target=self._play, args=(token, line), daemon=True,
                                           name="CtrlSpeakLocalVoice")
            try:
                self.worker.start()
            except RuntimeError:
                self._token = None
                self._error = "Windows voice could not start."
                return False
            return True

    @staticmethod
    def _interrupt(process):
        if process is None:
            return
        try:
            if process.poll() is None:
                process.kill()
        except OSError:
            pass

    def stop(self):
        with self._lock:
            self._error = ""
            if self._token is None:
                return
            self._quiet_until = self._clock() + ECHO_TAIL
            self._token = None
            process, self._process = self._process, None
        self._interrupt(process)

    def _play(self, token, line):
        process = None
        error = ""
        try:
            passive = getattr(self._host, "_passive_listener", None)
            if passive is not None:
                passive.notify_yield()
                if not passive.wait_until_released(timeout=.4):
                    error = "Pause listening before reading a reply."
                    return
            with self._lock:
                if token is not self._token:
                    return
            process = self._launch()
            with self._lock:
                if token is not self._token:
                    return
                self._process = process
            # Plain text travels only through the private pipe. Even the process
            # command line, crash diagnostics and exception logs stay text-free.
            process.communicate(input=line.encode("utf-8"), timeout=120)
            if process.returncode:
                error = "No local Windows voice available. Check Speech settings and audio output."
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            error = "Could not read aloud. Check Windows speech and audio output."
        finally:
            self._interrupt(process)
            if process is not None:
                try:
                    process.wait(timeout=2)
                except (OSError, subprocess.SubprocessError):
                    pass
                if process.stdin is not None:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
            with self._lock:
                if token is self._token:
                    self._token = self._process = None
                    self._quiet_until = self._clock() + ECHO_TAIL
                    self._error = error
