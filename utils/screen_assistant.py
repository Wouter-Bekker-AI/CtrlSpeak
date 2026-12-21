"""One spoken goal -> live candidates -> one pointer gesture or a clarification."""
from __future__ import annotations

from utils.command_intents import Intent, Unavailable, normalized, parse
from utils.screen_targets import Query, interpret
from utils import screen_windows, screen_vision


class ScreenAssistant:
    def __init__(self, commands):
        self.commands = commands
        self.enabled = self.vision = self.live = False

    def off(self):
        self.enabled = self.vision = self.live = False

    def handle(self, job, text):
        c = self.commands
        if not self.enabled:
            return False
        words = normalized(text).strip(" .!?")
        if words in ("cancel", "stop", "pause", "stop listening", "stop assistant", "go to sleep"):
            c.cancel("Microphone off")
            return True
        direct = parse(text)
        if direct and not direct.label:
            return False
        if words.startswith(("plan ", "plan,", "assist ", "assist,", "run ", "run,")):
            return False
        query = interpret(text)
        if not query:
            # Keep local plans intact. Visual descriptions can be free-form.
            if " then " in words or not self.vision or not words or len(words) > 260:
                return False
            query = Query(text, visual=True)
        valid = lambda: self.enabled and c._current(job)
        with c.lock:
            if not valid():
                return True
            job.intent = Intent("point" if query.point else "click", query.description)
            c.title, c.phase, c.message = "Finding the target", "checking", "Reading visible controls…"
        hits = [] if query.visual else screen_windows.locate(job.target, query, valid)
        if not hits and valid():
            if query.browser and job.target.app not in screen_windows.BROWSER_APPS.values():
                raise Unavailable("Bring the browser into view and try again.")
            with c.lock:
                if not valid():
                    return True
                c.message = "Reading the screen…"
            hits = screen_vision.locate(job.target, query, valid, c.decision if self.vision else None)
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
                job.deadline = c.clock() + 20
                return True
            hit = hits[0]
            if not query.point and (hit.needs_review or
                    (hit.source == "OCR" and (self.live or query.role == "tabitem"))):
                job.choices = (hit,)
                c.rect = list(hit.rect)
                c.phase, c.title, c.message = "choose", "Check the target", hit.source + " · Click to confirm or Esc to cancel"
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
            c._spawn(job, lambda request: self.act(request, hit))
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
            c.title = "Pointing" if job.intent.action == "point" else "Clicking"
            c.message, c.phase = hit.caption, "aiming"
            c.rect = list(hit.rect)
            job.deadline = min(job.deadline or c.clock()+10, c.clock()+10)
        if job.intent.action == "point":
            if not screen_windows.unchanged(hit) or not valid():
                raise Unavailable("The target moved.")
            c._finish(job, "Located on screen", outline=list(hit.rect))
        else:
            outcome = screen_windows.dispatch(hit, valid, arrived)
            c._finish(job, outcome)
