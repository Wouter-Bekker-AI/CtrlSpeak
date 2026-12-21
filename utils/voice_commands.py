"""Single-flight, session-only push-to-command control, independent of dictation."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time

from utils.command_intents import Unavailable, parse, recognize
from utils.config_paths import get_logger

log = get_logger()
KEYS = ("f8", "f9", "f10")
TIMEOUT = 15.0


@dataclass
class Request:
    number: int
    started: float
    target: object
    stop: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    released: float = 0
    deadline: float = 0
    intent: object = None
    evidence: object = None
    route: str = ""


class Commands:
    def __init__(self, host, desktop, *, clock=time.monotonic):
        self.host, self.desktop, self.clock = host, desktop, clock
        self.lock = threading.RLock()
        self.enabled = self.actions = self.read = False
        self.key = "f8"
        self.serial = 0
        self.request = None
        self.worker = None
        self.panel = None
        self.rect = None
        self.phase, self.title, self.message = "idle", "Ready", ""
        self.until = 0
        self.history = deque(maxlen=8)

    def busy(self):
        # Called from the host's transcription lock. No reverse lock acquisition.
        return self.request is not None or (self.worker is not None and self.worker.is_alive())

    def configure(self, enabled, actions, read, key):
        if key not in KEYS:
            raise ValueError("Select F8, F9 or F10.")
        with self.lock:
            if enabled and key in (self.host.settings.get("dictation_primary_key"),
                                   self.host.settings.get("dictation_secondary_key")):
                raise ValueError("Choose a different key from both dictation shortcuts.")
            self.cancel()
            self.enabled = enabled is True
            self.actions = self.enabled and actions is True
            self.read = self.enabled and read is True
            self.key = key
            self.phase, self.title, self.message = "idle", "Ready", ""
            self.rect = self.panel = None
            if not self.enabled:
                self.history.clear()

    def snapshot(self):
        with self.lock:
            now = self.clock()
            job = self.request
            return dict(enabled=self.enabled, actions=self.actions, read=self.read, key=self.key,
                        phase=self.phase, title=self.title, message=self.message,
                        number=self.serial, busy=self.busy(), history=list(self.history),
                        rect=self.rect, visible=bool(job or now < self.until),
                        seconds=max(0, int(job.deadline - now + .99)) if job else 0)

    def _finish(self, job, message, *, outline=None):
        with self.lock:
            if job is not self.request:
                return
            self.request = None
            self.rect, self.panel = outline, None
            self.outline_target = job.target
            self.phase, self.message = "result", message
            self.until = self.clock() + (4 if outline else 3)
            duration = max(0, round(1000 * (self.clock() - (job.released or job.started))))
            self.history.appendleft(dict(action=job.intent.action.capitalize() if job.intent else "Voice",
                                         route=job.route, result=message, elapsed=duration,
                                         app=job.target.app if job.target else ""))
            # Keep spoken control labels out of the history and logs.
            if not job.intent or job.intent.label:
                self.title = "Highlight" if job.intent else "Command"

    def cancel(self, message="Cancelled"):
        with self.lock:
            job = self.request
            if not job:
                self.until = 0
                self.rect = None
                return False
            job.cancelled.set()
            job.stop.set()
            if self.phase == "running":
                message = "Stopped · Check the browser before trying again."
            self._finish(job, message)
            return True

    def _spawn(self, job, handler):
        self.worker = threading.Thread(target=self._work, args=(job, handler),
                                       daemon=True, name="CtrlSpeakCommand")
        try:
            self.worker.start()
        except RuntimeError:
            self._finish(job, "Could not start command processing.")

    def _work(self, job, handler):
        try:
            handler(job)
        except Unavailable as error:
            self._finish(job, str(error))
        except Exception as error:
            log.warning("Command worker stopped [%s]", type(error).__name__)
            self._finish(job, "Command interrupted. Check the microphone, provider or browser.")

    def start(self):
        with self.lock:
            if not self.enabled or self.busy() or not self.host.client_enabled:
                return False
            self.serial += 1
            job = self.request = Request(self.serial, self.clock(), self.desktop.foreground())
            self.rect = self.panel = None
            self.phase, self.title = "listening", "Listening for a command"
            self.message = "Release " + self.key.upper() + " to preview  ·  Esc cancels"
            self._spawn(job, self._listen)
            return True

    def release(self):
        with self.lock:
            job = self.request
            if job and self.phase == "listening":
                job.released = self.clock()
                if job.released - job.started < .2 or job.released - job.started > 10:
                    self.cancel("Hold the key for 0.2 to 10 seconds.")
                    return
                self.phase, self.title, self.message = "recognizing", "Recognizing command", "Esc cancels"
                job.stop.set()

    def _listen(self, job):
        path = self.host.create_recording_file_path()
        try:
            if job.cancelled.is_set():
                return
            self.host._set_pyaudio_capture_pending(True)
            try:
                self.host.record_audio(path, job.stop)
            finally:
                self.host._set_pyaudio_capture_pending(False)
            if job.cancelled.is_set() or not job.released:
                self._finish(job, "Recording stopped. No audio submitted.")
                return
            if Path(path).stat().st_size < 128:
                raise Unavailable("No audio captured. Try holding the key longer.")
            text, job.route = recognize(path, job.cancelled, self.host)
        finally:
            self.host.cleanup_recording_file(path)
        self.propose(job, text)

    def _current(self, job):
        return (self.request is job and not job.cancelled.is_set() and self.enabled
                and (not job.deadline or self.clock() < job.deadline)
                and self.host.client_enabled and self.desktop.foreground() == job.target)

    def propose(self, job, text):
        with self.lock:
            if not self._current(job):
                self._finish(job, "Target changed. No action taken.")
                return
            job.intent = intent = parse(text)
            if not intent:
                self._finish(job, "No match · Use one short command.")
                return
            self.title = intent.title
            if intent.label and not self.read:
                self._finish(job, "Preview only · Read-only highlighting is off.")
                return
            if not intent.label and not self.actions:
                self._finish(job, "Preview only · No input sent.")
                return
            if not job.target:
                self._finish(job, "Unsupported window. No action taken.")
                return
            self.phase, self.message = "checking", "Checking " + job.target.app + " locally…"
        evidence = self.desktop.inspect(job.target, intent)
        with self.lock:
            if not self._current(job):
                self._finish(job, "Window changed. Try again.")
                return
            if intent.label:
                self._finish(job, "One exact match · Read only", outline=evidence)
                return
            job.evidence = evidence
            job.deadline = self.clock() + TIMEOUT
            self.phase, self.message = "review", job.target.app + "  ·  " + job.route

    def approve(self, number):
        with self.lock:
            job = self.request
            if (not job or self.phase != "review" or number != job.number or not self.actions
                    or not job.intent or job.intent.label):
                return False
            if not self._current(job):
                self.cancel("Expired or changed target. No input sent.")
                return False
            self.phase, self.message = "running", "Rechecking " + job.target.app + "…"
            self._spawn(job, self._execute)
            return True

    def _execute(self, job):
        result = self.desktop.execute(job.target, job.intent, job.evidence,
                                      lambda: self.actions and self._current(job))
        self._finish(job, result)

    def poll(self, healthy=True):
        with self.lock:
            job = self.request
            if not job:
                if self.rect and (self.clock() >= self.until or
                                  self.desktop.foreground() != self.outline_target):
                    self.cancel()
                return
            age = self.clock() - job.started
            if not healthy or not self._current(job) or age > 60:
                self.cancel("Expired or interrupted. Try again.")
            elif self.phase == "listening" and age >= 10:
                self.cancel("Recording limit reached. No audio submitted.")

    def mouse(self, x, y, left):
        with self.lock:
            if self.panel and self.phase == "review" and left:
                a, b, w, h = self.panel
                if a <= x < a+w and b <= y < b+h:
                    return
            self.cancel()
