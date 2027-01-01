"""Resolve windows and controls dynamically for one spoken desktop request."""
from __future__ import annotations

import re
from utils.command_intents import Intent, Unavailable, normalized, parse
from utils.opensky import numbers
from utils.screen_targets import Query, interpret
from utils import desktop_windows, screen_windows, screen_vision
from utils.guide_session import Guide, guide_control, guide_goal
from utils.screen_privacy import scrub
from utils.window_intents import Scope, WindowCommand, desktop_steps, scoped_control, window_command, pointer_request


# Only explicit, unambiguous requests enter read-only Q&A automatically.
# The switch stays on for every subsequent utterance until the user leaves.
_SCREEN_QUESTION = re.compile(
    r"^(?:(?:please|can you|could you|would you)\s+)*(?:ask\s*:|ask only\b|"
    r"(?:describe|explain|summari[sz]e|read)\s+(?:this|my (?:screen|window)|the current|what i(?:’|'| a)m)\b|"
    r"what(?:’s|'s| is) (?:on (?:my|the|this) screen|this (?:dialog|error|window))\b|"
    r"what (?:am i (?:seeing|looking at)|does (?:this|that) (?:mean|say))\b)", re.I,
)


class ScreenAssistant:
    def __init__(self, commands):
        self.commands = commands
        self.enabled = self.vision = self.live = self.tasks = False
        self.previous = self.last_hit = self.last_tab = None
        self.clear_numbers()

    # This grant belongs to the running assistant session, never to a saved API key.
    @property
    def vision(self):
        return self.gemini_scope in ("window", "desktop")

    @vision.setter
    def vision(self, enabled):
        # The original checkbox only ever granted the active window.
        self.gemini_scope = "window" if enabled else "text"

    def clear_numbers(self):
        self.pages = ()
        self.page = 0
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
            badges = self.badges if self.badges and c._same_window(self.badge_window) and c.clock() < self.expires else ()
            if command in ("next", "previous"):
                if not badges:
                    raise Unavailable("Say “Show numbers” to refresh.")
                self.page = (self.page + (1 if command == "next" else -1)) % len(self.pages)
                self.badges = self.pages[self.page]
                self.expires = c.clock()+numbers.LIFETIME
                job.intent = Intent("numbers")
                c._finish(job, f"Page {self.page+1} of {len(self.pages)} · Say a number")
                return True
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
                self.pages = tuple(positions) if isinstance(positions[0][0], tuple) else (tuple(positions),)
                self.badges = self.pages[0]
                self.badge_window = job.target
                self.expires = c.clock() + numbers.LIFETIME
                c._finish(job, "Say “Click number 1” · Esc hides numbers")
        return True

    def off(self):
        self.clear_numbers()
        self.enabled = self.vision = self.live = self.tasks = False
        self.previous = self.last_hit = self.last_tab = None

    def _recall(self, job, back):
        c = self.commands
        prior = self.last_tab if back else self.last_hit
        if not prior or not job.target or (prior.window.hwnd, prior.window.pid) != (job.target.hwnd, job.target.pid):
            raise Unavailable("No recent target for this window.")
        hits = [h for h in screen_windows.elements(job.target, prior.role == "tabitem")
                if h.identity == prior.identity and h.role == prior.role and h.name == prior.name
                and (h.role == "tabitem" or h.owner == prior.owner) and screen_windows.visible(job.target, h.center)]
        if len(hits) != 1:
            raise Unavailable("That control has changed. Try the name.")
        job.intent = Intent("click", prior.name)
        job.route += " · History"
        return self._present(job, hits, Query(prior.name))

    def handle(self, job, text):
        c = self.commands
        if not self.enabled:
            return False
        words = normalized(text).strip(" .!?")
        if words in ("cancel", "stop", "pause", "stop listening", "stop assistant", "go to sleep"):
            c.cancel("Microphone off")
            return True
        # Intercept an explicit walkthrough before every mutating local route,
        # including workflows, window commands, number selection and recall.
        goal = guide_goal(text)
        current = getattr(c, "guide", None)
        if not current and not getattr(job, "guide", None) and (
                getattr(c, "ask_only", False) or getattr(job, "ask_only", False)
                or _SCREEN_QUESTION.match(text.strip())):
            from utils.desktop_tasks import Runner
            with c.lock:
                if not c._current(job) or (job.ask_only and not c.ask_only):
                    raise Unavailable("The question was interrupted. No input sent.")
                if not c.ask_only:
                    c.clear_conversation()
                    self.clear_numbers()
                    self.previous = self.last_hit = self.last_tab = None
                    c.ask_only = True
                job.ask_only = True
                if not self.tasks or not c.effective_task_provider():
                    raise Unavailable("Ask only needs Autonomous tasks and an available engine. No input sent.")
            Runner(c, job, text).run()
            return True
        if current or getattr(job, "guide", None) or goal is not None:
            from utils.desktop_tasks import Runner
            with c.lock:
                if not c._current(job) or (job.guide and job.guide is not current):
                    raise Unavailable("The guide ended. No input sent.")
                choice = guide_control(words)
                if current and choice == "end":
                    c.clear_conversation()
                    c._finish(job, "Guide ended.")
                    return True
                if current and choice == "back":
                    c.clear_annotations()
                    moved = current.move(-1, c.clock())
                    job.answer_kind = "guide"
                    c._finish(job, "Previous hint" if moved else "First step")
                    return True
                provider = c.effective_task_provider() if self.tasks else ""
                if not provider:
                    raise Unavailable("Turn on Autonomous tasks and choose an available engine for a guide.")
                if current and provider != current.provider:
                    c.clear_conversation()
                    raise Unavailable("The engine changed. Start a new guide.")
                if goal is not None:
                    if not goal:
                        raise Unavailable("Describe what you want to learn after “Guide me through”.")
                    c.clear_conversation()
                    self.clear_numbers()
                    c.guide = Guide(scrub(goal)[:600], provider, c.clock())
                job.guide = c.guide
                if not job.guide:
                    raise Unavailable("The guide ended. No input sent.")
                if words in ("check screen", "check again", "refresh hint"):
                    job.refresh_hint = True
            Runner(c, job, text).run()
            return True
        if self._numbers(job, numbers.command(text, bool(self.badges))):
            return True
        if re.fullmatch(r"(?:please )?(?:click|press|tap)(?: on)? (?:that|it) again", words):
            return self._recall(job, False)
        if re.fullmatch(r"(?:go|switch|take me) back to (?:the |my )?(?:tab i was (?:using|on)|last used tab|previously used tab)", words):
            return self._recall(job, True)
        if words.startswith(("plan ", "plan,", "assist ", "assist,", "run ", "run,")):
            return False
        sequence = desktop_steps(text)
        if self.tasks:
            from utils.desktop_tasks import Runner, requested
            conv = getattr(c, "conversation", None)
            continuing_conv = bool(conv and (conv.pending_question or conv.paused_goal))
            provider = c.effective_task_provider() if hasattr(c, "effective_task_provider") else getattr(c, "task_provider", "")
            if provider == "openai" or self.vision or continuing_conv or (not sequence and requested(text)):
                Runner(c, job, re.sub(r"^task[, ]+", "", text, flags=re.I)).run()
                return True
        if sequence:
            text, job.follow_up = sequence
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
                if self.tasks:
                    Runner(c, job, text).run()
                    return True
                from utils.command_ai import safe_goal
                if " then " in words or not words or len(words) > 260:
                    return False
                # Goal descriptions need not start with a literal click verb.
                if (c.decision.enabled and c.decision.labels and safe_goal(words) and
                        re.match(r"^(?:(?:could|can|would) you )?(?:please )?(?:make|increase|decrease|enlarge|reduce|expand|collapse|hide|show|go|return|take me|change|adjust) ", words)):
                    query = Query(words)
                    scope = Scope()
                elif self.vision:
                    query = Query(control, visual=True)
                else:
                    return False
            job.control_query = query
            intent = Intent("point" if query.point else gesture, query.description)
        with c.lock:
            if not c._current(job):
                return True
            job.intent = intent
            job.window_task = task
            c.title, c.phase, c.message = "Finding the target", "checking", "Reading visible controls…"
        if scope is not None:
            try:
                rows = desktop_windows.find(scope, job.target, self.previous)
            except Unavailable as exc:
                if self.tasks and task is not None and "no matching window" in str(exc).casefold():
                    from utils.desktop_tasks import Runner
                    Runner(c, job, text).run()
                    return True
                raise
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
        def decide(options):
            if not valid():
                return None
            with c.lock:
                c.message = f"Decision 2 · Comparing {len(options)} controls…"
            try:
                hit = c.decision.control(query.description, options, valid)
            except Unavailable as exc:
                job.decision_error = str(exc)
                return None
            if hit and valid():
                job.route += " · Decision 2"
                return hit

        if not query.visual:
            options = {"scoped": True} if scoped else {}
            if c.decision.enabled and c.decision.labels:
                options["decide"] = decide
            hits = screen_windows.locate(target, query, valid, **options)
        if not hits and query.desired is not None:
            raise Unavailable("No matching switch with a readable on/off state.")
        if not hits and query.context and not self.vision:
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
                raise Unavailable(job.decision_error or "No visible match. Try “Show numbers” or enable Gemini vision.")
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

        query = job.control_query
        if query and query.desired is not None:
            if hit.state is None or hit.method != "toggle":
                raise Unavailable("That control does not expose an on/off switch.")
            if hit.state == query.desired:
                if not valid() or not screen_windows.unchanged(hit):
                    raise Unavailable("Switch changed. Try again.")
                self._complete(job, "Verified · Already " + ("on" if hit.state else "off"))
                return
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
            previous_tab = hit.previous_tab
            if job.intent.action == "click":
                outcome = screen_windows.dispatch(hit, valid, arrived)
            else:
                outcome = screen_windows.dispatch(hit, valid, arrived, job.intent.action)
            with c.lock:
                if c.request is job and self.enabled:
                    self.previous = hit.window
                    if hit.source == "Windows" and job.intent.action == "click":
                        self.last_hit = hit
                    if previous_tab and outcome == "Verified · Tab selected":
                        self.last_tab = previous_tab
                    job.target = hit.window
            self._complete(job, outcome)

    def _complete(self, job, result):
        """Only an observed outcome can start the next, newly grounded action."""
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
                c._finish(job, result + " · Remaining steps skipped")
                return
            job.target = current
            job.changing_window = False
            if not c._current(job):
                c._finish(job, result + " · Remaining steps expired")
                return
            gesture, query = job.follow_up[0]
            job.follow_up = job.follow_up[1:]
            job.index += 1
            job.decision_error = ""
            job.window_task = job.delivered = c.rect = None
            job.control_query = query
            job.intent = Intent(gesture, query.description)
            job.deadline = c.clock() + 15
            c.title, c.phase, c.message = f"Step {job.index+1} of {job.index+1+len(job.follow_up)}", "checking", "Reading the updated window…"
        self._controls(job, current, scoped=True)
