"""Resolve windows and controls dynamically for one spoken desktop request."""
from __future__ import annotations

from utils.command_intents import Intent, Unavailable, normalized, parse
from utils.opensky import numbers
from utils.screen_targets import Query, interpret
from utils import desktop_windows, screen_windows, screen_vision
from utils.window_intents import Scope, WindowCommand, desktop_pair, scoped_control, window_command, pointer_request


class ScreenAssistant:
    def __init__(self, commands):
        self.commands = commands
        self.enabled = self.vision = self.live = False
        self.previous = None
        self.clear_numbers()

    def clear_numbers(self):
        self.badges = ()
        self.badge_window = None
        self.expires = 0.

    def points(self):
        if not self.enabled or self.commands.clock() >= self.expires:
            return []
        return [[x, y] for _, x, y in self.badges]

    def _numbers(self, job, command):
        c = self.commands
        with c.lock:
            if not self.enabled or not c._current(job):
                return True
            badges = self.badges if job.target == self.badge_window and c.clock() < self.expires else ()
            self.clear_numbers()
            if command is None:
                return False
            job.intent = Intent("numbers")
            c.title = "Numbered controls"
            if command == "hide":
                c._finish(job, "Numbers hidden")
                return True
            if command != "show":
                if not 1 <= command <= len(badges):
                    raise Unavailable("No such number. Say “Show numbers” to refresh.")
                hit = badges[command-1][0]
                job.intent = Intent("click", hit.name)
            else:
                if not job.target:
                    raise Unavailable("Focus the app you want to number.")
                c.phase, c.message = "checking", "Finding controls…"
        if command != "show":
            return self._present(job, [hit], Query(hit.name))
        valid = lambda: self.enabled and c._current(job)
        positions = screen_windows.numbered(job.target, valid)
        with c.lock:
            if valid():
                if not positions:
                    raise Unavailable("No visible controls to number in this window.")
                self.badges = tuple(positions)
                self.badge_window = job.target
                self.expires = c.clock() + numbers.LIFETIME
                c._finish(job, "Say “Click number 1” · Esc hides numbers")
        return True

    def off(self):
        self.clear_numbers()
        self.enabled = self.vision = self.live = False
        self.previous = None

    def handle(self, job, text):
        c = self.commands
        if not self.enabled:
            return False
        words = normalized(text).strip(" .!?")
        if words in ("cancel", "stop", "pause", "stop listening", "stop assistant", "go to sleep"):
            c.cancel("Microphone off")
            return True
        if self._numbers(job, numbers.command(text, bool(self.badges))):
            return True
        if words.startswith(("plan ", "plan,", "assist ", "assist,", "run ", "run,")):
            return False
        pair = desktop_pair(text)
        if pair:
            text, gesture, query = pair
            job.follow_up = (gesture, query)
        task = window_command(text)
        control, scope = scoped_control(text)
        direct = parse(control)
        if task:
            intent = Intent(task.action)
            scope = task.source
        elif direct and direct.action in ("scroll up", "scroll down"):
            intent = direct
            scope = scope or Scope()
        elif direct and not direct.label:
            return False
        else:
            gesture, control = pointer_request(control)
            query = interpret(control)
            if not query:
                if " then " in words or not self.vision or not words or len(words) > 260:
                    return False
                query = Query(control, visual=True)
            job.control_query = query
            intent = Intent("point" if query.point else gesture, query.description)
        with c.lock:
            if not c._current(job):
                return True
            job.intent = intent
            job.window_task = task
            c.title, c.phase, c.message = "Finding the target", "checking", "Reading visible controls…"
        if scope is not None:
            rows = desktop_windows.find(scope, job.target, self.previous)
            if len(rows) > 1:
                with c.lock:
                    if c._current(job):
                        if len(rows) > 5:
                            raise Unavailable("Several windows. Say part of the title and screen number.")
                        job.choices = tuple(rows)
                        c.phase, c.title, c.message = "choose", "Which window?", "Choose an app or press Esc."
                        job.deadline = c.clock()+20
            else:
                self._window(job, rows[0])
        else:
            self._controls(job, job.target, scoped=False)
        return True

    def _window(self, job, row):
        c = self.commands

        def valid():
            return self.enabled and c._current(job)

        def begin():
            with c.lock:
                if not valid():
                    return False
                # Windows can change focus as a direct result of a window operation.
                job.changing_window = True
                return True

        with c.lock:
            if not valid():
                return
            c.title, c.message = job.intent.action.capitalize(), row.caption
            job.deadline = c.clock()+15
        if job.window_task:
            result = desktop_windows.operate(row, job.window_task, valid, begin, c.desktop.foreground)
            with c.lock:
                if valid():
                    self.previous = row.target
                    job.target = row.target
                    job.source = "Windows"
                    job.route += " · Windows"
                else:
                    return
            self._complete(job, result)
            return

        if row.minimized or row.target != job.target:
            try:
                desktop_windows.operate(row, WindowCommand("focus", Scope()), valid, begin, c.desktop.foreground)
            finally:
                with c.lock:
                    current = c.desktop.foreground()
                    job.changing_window = False
                    if current and (current.hwnd, current.pid) == (row.target.hwnd, row.target.pid):
                        job.target = current
            if not valid() or not current or current.hwnd != row.target.hwnd:
                raise Unavailable("Windows did not focus that app.")
        else:
            desktop_windows.validate(row)
        if job.intent.action.startswith("scroll "):
            def arrived(point):
                with c.lock:
                    if valid():
                        job.delivered = point
            with c.lock:
                if not valid():
                    return
                c.phase = "aiming"
            result = screen_windows.scroll(job.target, job.intent.action, valid, arrived)
            c._finish(job, result)
            return
        self._controls(job, job.target, scoped=True)

    def _controls(self, job, target, *, scoped):
        c = self.commands
        query = job.control_query
        valid = lambda: self.enabled and c._current(job)
        if not valid():
            return
        hits = []
        if not query.visual:
            if scoped:
                hits = screen_windows.locate(target, query, valid, scoped=True)
            else:
                hits = screen_windows.locate(target, query, valid)
        if not hits and query.context:
            raise Unavailable("No control in that group. Try “Show numbers”.")
        if not hits and valid():
            if not target or (query.browser and target.app not in screen_windows.BROWSER_APPS.values()):
                raise Unavailable("Bring the browser into view and try again.")
            with c.lock:
                if not valid():
                    return True
                c.message = "Reading the screen…"
            hits = screen_vision.locate(target, query, valid, c.decision if self.vision else None)
        return self._present(job, hits, query)

    def _present(self, job, hits, query):
        c = self.commands
        valid = lambda: self.enabled and c._current(job)
        with c.lock:
            if not valid():
                return True
            if not hits:
                raise Unavailable("No visible match. Try the label or enable Gemini vision.")
            if len(hits) > 1:
                if len(hits) > 5:
                    raise Unavailable("Several matches. Say more of the name.")
                job.choices = tuple(hits)
                c.phase, c.title, c.message = "choose", "Which one?", "Choose a target or press Esc."
                if hits[0].suggestion:
                    c.title = "Closest matches"
                job.deadline = c.clock() + 20
                return True
            hit = hits[0]
            if not query.point and (hit.needs_review or
                    (hit.source == "OCR" and (self.live or query.role == "tabitem"))):
                job.choices = (hit,)
                c.rect = list(hit.rect)
                c.phase, c.title, c.message = "choose", "Check the target", hit.source + " · Click to confirm or Esc to cancel"
                if hit.suggestion:
                    c.title = "Closest match"
                job.deadline = c.clock() + 20
                return True
        self.act(job, hit)
        return True

    def choose(self, number, index):
        c = self.commands
        with c.lock:
            job = c.request
            if (not job or not self.enabled or job.number != number or c.phase != "choose"
                    or not 0 <= index < len(job.choices) or not c._current(job)):
                return False
            hit = job.choices[index]
            job.choices = ()
            c.phase = "checking"
            c.rect = None
            action = self._window if isinstance(hit, desktop_windows.Window) else self.act
            c._spawn(job, lambda request: action(request, hit))
            return True

    def act(self, job, hit):
        c = self.commands

        def valid():
            return self.enabled and c._current(job)

        def arrived(point):
            with c.lock:
                if valid():
                    job.delivered = point

        with c.lock:
            if not valid():
                return
            job.route += " · " + hit.source
            job.source = hit.source
            c.title = "Pointing" if job.intent.action == "point" else job.intent.action.capitalize()
            c.message, c.phase = hit.caption, "aiming"
            c.rect = list(hit.rect)
            job.deadline = min(job.deadline or c.clock()+10, c.clock()+10)
        if job.intent.action == "point":
            if not screen_windows.unchanged(hit) or not valid():
                raise Unavailable("The target moved.")
            c._finish(job, "Located on screen", outline=list(hit.rect))
        else:
            if job.intent.action == "click":
                outcome = screen_windows.dispatch(hit, valid, arrived)
            else:
                outcome = screen_windows.dispatch(hit, valid, arrived, job.intent.action)
            with c.lock:
                if c.request is job and self.enabled:
                    self.previous = hit.window
                    job.target = hit.window
            self._complete(job, outcome)

    def _complete(self, job, result):
        """Only an observed outcome can start a second, newly grounded action."""
        c = self.commands
        with c.lock:
            if not job.follow_up:
                c._finish(job, result)
                return
            if c.request is not job or not self.enabled:
                return
            current = c.desktop.foreground()
            if (not result.startswith("Verified · ") or not current or not job.target
                    or (current.hwnd, current.pid) != (job.target.hwnd, job.target.pid)):
                c._finish(job, result + " · Second step skipped")
                return
            job.target = current
            job.changing_window = False
            if not c._current(job):
                c._finish(job, result + " · Second step expired")
                return
            gesture, query = job.follow_up
            job.follow_up = ()
            job.window_task = job.delivered = c.rect = None
            job.control_query = query
            job.intent = Intent(gesture, query.description)
            job.deadline = c.clock() + 15
            c.title, c.phase, c.message = "Step 2 of 2", "checking", "Reading the updated window…"
        self._controls(job, current, scoped=True)
