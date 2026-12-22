"""A Freefall-style observe, act, settle and replan loop for the Windows assistant."""
from __future__ import annotations

from collections import Counter
import re
import threading
import time
from urllib.parse import urlsplit

from utils import command_desktop, screen_vision, screen_windows as win, task_desktop as desk, task_model
from utils.command_intents import Intent, Unavailable, normalized
from utils.freefall.commands import Command, PIXELS, model_space, parse_all
from utils.screen_targets import Hit, Query

LIMIT = 16
RISK = re.compile(r"\b(send|post|share|commit|submit|upload|download|remove|delete|erase|pay|buy|"
                  r"publish|order|book|email|approve|cancel|log ?in|sign ?in|sign ?out|install|"
                  r"allow|accept|save|close|discard|run|apply|reset|transfer|subscribe)\b", re.I)
SEARCH = re.compile(r"\b(search|find|look up|filter|lookup)\b", re.I)


def requested(text):
    words = normalized(text)
    return (words.startswith(("task ", "task,", "do this ", "open ", "launch ", "search ", "navigate ",
                              "start ", "go online ", "look up ", "type ", "enter ", "fill "))
            or bool(re.search(r"\b(?:go to|visit|load) (?:https?://|www\.|(?:[\w-]+\.)+[a-z]{2,}\b)", words))
            or bool(re.search(r"\b(?:and then|then|and (?:search|find|open|click|go|select|type|navigate))\b", words)))


def parse_action(answer, view):
    image_size = view.prompt.get("image_size") or (None, None)
    line = answer["action"]
    if not line.isprintable() or len(line) > 600:
        raise Unavailable("Expected one action. Task stopped.")
    space = model_space(screen_vision.MODEL) if image_size[0] else PIXELS
    parsed = parse_all(line, elements=view.table, width=image_size[0], height=image_size[1], space=space)
    cmd = parsed[0] if len(parsed) == 1 else None
    if not isinstance(cmd, Command) or cmd.verb not in {
            "open", "el_press", "el_focus", "el_type", "press", "click", "double", "point",
            "scroll", "wait", "drag", "say", "done"}:
        raise Unavailable("No usable action on this screen. Task stopped.")
    if cmd.verb in ("click", "double", "drag") and not image_size[0]:
        raise Unavailable("A visual point needs a current image.")
    return cmd


def contains_words(goal, value):
    words = set(re.findall(r"\w+", goal.casefold()))
    requested_words = set(re.findall(r"\w+", value.casefold()))
    return bool(requested_words) and requested_words <= words


def review_needed(cmd, goal, hit, previous):
    if hit and (hit.needs_review or RISK.search(hit.name) or hit.anonymous):
        return True
    if cmd.verb == "open":
        name = cmd.args["text"]
        address = desk.link(name)
        if address:
            url = urlsplit(address)
            domain = url.hostname.removeprefix("www.")
            host = domain.partition(".")[0]
            literal = re.escape(address.casefold())
            if re.search(r"(?<![\w./])" + literal + r"(?=$|[\s,!?])", goal.casefold()):
                return False
            if url.query or url.fragment or url.path not in ("", "/") or url.port:
                return True
            # A spoken brand only implies its exact .com host, never a substring.
            if re.search(r"(?<![\w.-])(?:www\.)?" + re.escape(domain) + r"(?![\w.-])", goal.casefold()):
                return False
            if domain == host + ".com" and len(host) >= 3:
                spoken = r"\s*".join(re.escape(ch) for ch in host)
                return not re.search(r"(?<![\w.-])" + spoken + r"(?![\w.-])", goal.casefold())
            return True
        return not contains_words(goal, name)
    if cmd.verb == "el_type":
        return not contains_words(goal, cmd.args["text"]) or bool(RISK.search(goal))
    if cmd.verb == "press" and cmd.args["keys"] == ["return"]:
        return not (previous and SEARCH.search(goal))
    return cmd.verb in ("click", "double", "drag", "point")


class Runner:
    """One task owns the same command ticket from microphone to final observation."""
    def __init__(self, commands, job, goal):
        self.c, self.job, self.goal = commands, job, goal
        self.approved = threading.Event()
        self.history = []
        self.recent = Counter()
        self.attempts = Counter()
        self.last_field = None
        self.last_changed = False
        self.mutations = 0
        self.seq = 0
        self.refreshes = 0
        self.ocr = False
        self.route = "Helium" if commands.planner else "Gemini"
        self.share_image = bool(not commands.planner and commands.assistant.vision)

    def valid(self):
        return (self.c.assistant.tasks and self.c.assistant.enabled and self.c.actions
                and self.c._current(self.job))

    def stage(self, phase, message, *, rect=None):
        with self.c.lock:
            if not self.valid():
                raise Unavailable("Task interrupted.")
            self.c.phase = phase
            self.c.title = f"Task · Step {min(len(self.history)+1, LIMIT)} of {LIMIT}"
            self.c.message = message
            self.c.rect = rect

    def observe(self):
        self.stage("checking", "Inspecting the current window…")
        self.seq += 1
        view = desk.observe(self.seq, self.job.target, self.goal, self.share_image, self.valid, ocr=self.ocr)
        self.ocr = False
        return view

    def review(self, description, hit):
        c, job = self.c, self.job
        with c.lock:
            if not self.valid():
                raise Unavailable("Task interrupted.")
            self.approved.clear()
            c._renew(job)
            job.deadline = c.clock()+30
            c.rect = list(hit.rect) if hit else None
            c.title, c.phase = "Review task step", "review"
            c.message = description
        while not self.approved.wait(.05):
            if not self.valid():
                raise Unavailable("Review expired or cancelled.")
        self.stage("checking", "Checking the approved target…")
        time.sleep(.12)

    def approve(self):
        if not self.valid() or self.c.phase != "review" or self.approved.is_set():
            return False
        self.job.deadline = 0
        self.c.phase = "checking"
        self.c.panel = None
        self.approved.set()
        return True

    def begin(self):
        with self.c.lock:
            if not self.valid():
                raise Unavailable("Task interrupted.")
            self.job.changing_window = True
            return True

    def arrived(self, point):
        self.begin()
        self.job.delivered = point

    def settle(self, cmd, before):
        # Allow the action itself to change focus. Adopt only the new foreground,
        # and never keep the exception active during a model call.
        until = time.monotonic() + (3.5 if cmd.verb == "open" else .65)
        while True:
            if self.job.cancelled.wait(.18) or not self.valid():
                raise Unavailable("Task stopped.")
            current = self.c.desktop.foreground()
            if current and (cmd.verb != "open" or not desk.same(current, before.target)):
                break
            if time.monotonic() >= until:
                break
            if cmd.verb == "open" and current and desk.link(cmd.args["text"]) and time.monotonic() > until-2.7:
                break
        with self.c.lock:
            self.job.delivered = None
            self.job.changing_window = False
            if not current:
                raise Unavailable("No active window after this step.")
            self.job.target = current
        return self.observe()

    def target(self, view, cmd):
        if cmd.verb.startswith("el_"):
            return view.hits[cmd.args["el"]]
        if cmd.verb in ("click", "double", "drag"):
            if cmd.verb == "drag":
                view.check_pixels((cmd.args["x1"], cmd.args["y1"]), (cmd.args["x2"], cmd.args["y2"]))
                x, y = view.pixel(cmd.args["x1"], cmd.args["y1"])
            else:
                view.check_pixels((cmd.args["x"], cmd.args["y"]))
                x, y = view.pixel(cmd.args["x"], cmd.args["y"])
            if not win.visible(view.target, (x, y)):
                raise Unavailable("The visual target is covered.")
            patch = screen_vision._patch((x, y))
            return Hit(view.target, "region", "Visual target", (x-10, y-10, 20, 20),
                       screen_vision.fingerprint(screen_vision.capture(patch)), "Gemini")
        if cmd.verb == "point":
            query = Query(cmd.args["text"])
            options = win.locate(view.target, query, self.valid, scoped=True)
            if not options:
                selector = self.c.decision if self.share_image and self.c.assistant.vision else None
                options = screen_vision.locate(view.target, query, self.valid, selector)
            if len(options) != 1:
                raise Unavailable("The visual target was missing or ambiguous.")
            return options[0]
        return None

    def act(self, view, cmd, answer):
        if cmd.verb == "wait":
            if self.job.cancelled.wait(min(cmd.args["ms"], 2500)/1000):
                raise Unavailable("Task stopped.")
            self.ocr = True
            return "Waited and checked again"
        if cmd.verb != "open" and (not view.target or desk.BLOCKED.search(view.target.app)):
            raise Unavailable("Choose an ordinary app for this task.")
        hit = self.target(view, cmd)
        if (answer["review"] or review_needed(cmd, self.goal, hit, self.last_field)):
            detail = cmd.raw + (" · " + hit.caption if hit else "")
            if len(detail) > 220:
                raise Unavailable("Review text too long. Try a shorter task.")
            self.review(detail, hit)
        if not self.valid() or (view.target and not desk.same(self.c.desktop.foreground(), view.target)):
            raise Unavailable("Window changed. Task stopped.")
        if hit:
            self.stage("aiming", hit.caption, rect=list(hit.rect))
        else:
            self.stage("checking", "Acting · " + cmd.verb.capitalize())
        previous = self.last_field
        self.last_field = None
        if cmd.verb == "open":
            return desk.open_target(view, cmd.args["text"], self.valid, self.begin)
        win.protect(view.target)
        if cmd.verb == "el_focus" and hit.role not in ("edit", "combobox", "document"):
            raise Unavailable("Choose an editable field to focus.")
        if cmd.verb == "el_type":
            result = desk.fill(hit, cmd.args["text"], self.valid, self.arrived)
            self.last_field = (hit.identity, hit.role)
            return result
        if cmd.verb == "press":
            keys = desk.KEYS.get(tuple(cmd.args["keys"]))
            if not keys:
                raise Unavailable("Unsupported shortcut. Task stopped.")
            focus = desk.focused(view.target)
            if previous and previous != focus:
                raise Unavailable("The input field changed. Task stopped.")
            if not previous and view.target.focus != self.c.desktop.foreground().focus:
                raise Unavailable("The focused control changed.")
            was_focused = next(((h.identity, h.role) for h in view.hits.values() if h.focused), None)
            if was_focused and was_focused != focus:
                raise Unavailable("The focused control changed.")
            command_desktop._send(keys, self.valid)
            self.begin()
            return "Sent keyboard shortcut"
        if cmd.verb == "scroll":
            if not cmd.args["dy"] or cmd.args["dx"]:
                raise Unavailable("Choose a vertical scroll.")
            point = None
            if cmd.args["x"] or cmd.args["y"]:
                point = view.pixel(cmd.args["x"], cmd.args["y"])
            return win.scroll(view.target, "scroll down" if cmd.args["dy"] < 0 else "scroll up",
                              self.valid, self.arrived, point=point, ticks=min(abs(cmd.args["dy"]), 8))
        if cmd.verb == "drag":
            if not win.unchanged(hit):
                raise win.StaleTarget("The drag target moved.")
            return desk.drag(view, cmd.args, self.valid)
        gesture = "click"
        if cmd.verb == "double" or cmd.args.get("count") == 2:
            gesture = "double click"
        elif cmd.args.get("button") == "right":
            gesture = "right click"
        elif cmd.args.get("button", "left") != "left" or cmd.args.get("count", 1) > 2:
            raise Unavailable("Unsupported pointer gesture.")
        return win.dispatch(hit, self.valid, self.arrived, gesture)

    def finish(self, status, detail=""):
        with self.c.lock:
            if self.c.request is self.job:
                self.c.task_detail = " ".join(detail.split())[:160]
                self.c._finish(self.job, status)

    def run(self):
        job = self.job
        with self.c.lock:
            if not self.valid():
                raise Unavailable("Enable autonomous tasks first.")
            job.task = self
            job.intent = Intent("desktop task")
            job.route += " · " + self.route
            self.c.task_detail = ""
        current = self.observe()
        for turn in range(LIMIT+1):
            self.stage("checking", self.route + " · Deciding the next step…")
            answer = task_model.next_turn(self.c, self.goal, self.history, current, self.valid)
            cmd = parse_action(answer, current)
            if cmd.verb == "say":
                return self.finish("Task paused · More information needed", cmd.args["text"])
            if cmd.verb == "done":
                evidence = cmd.args["text"].strip()
                if (self.mutations and not self.last_changed) or not current.corroborates(evidence):
                    return self.finish("Could not verify the final action. Check the app.")
                unit = "action" if self.mutations == 1 else "actions"
                return self.finish(f"{self.route} reports completion · {self.mutations} {unit}", evidence)
            if turn == LIMIT:
                break
            # Adapt Freefall Brain._repeats and _after_repeat to one action per turn.
            identity = (current.target.pid, current.target.hwnd) if current.target else None
            if cmd.verb.startswith("el_"):
                hit = current.hits[cmd.args["el"]]
                action = (cmd.verb, hit.identity, hit.name, hit.state, cmd.args.get("text"))
            else:
                action = (cmd.verb, cmd.raw.casefold() if cmd.verb != "wait" else "")
            signature = (identity, action)
            # Carets, spinners and unrelated animation can change the picture
            # without advancing a task. Never enter the same text twice.
            maximum = 1 if cmd.verb == "el_type" else 6 if cmd.verb in ("scroll", "press") else 3
            if (self.recent[signature] >= (2 if cmd.verb == "wait" else 1)
                    or self.attempts[signature] >= maximum):
                return self.finish("Task stopped · Repeated step without progress")
            self.recent[signature] += 1
            self.attempts[signature] += 1
            try:
                result = self.act(current, cmd, answer)
            except win.StaleTarget:
                # An animated page moved the control before any click, text
                # or drag was sent. Never replay a possibly delivered action.
                if self.refreshes >= 2 or not self.valid():
                    raise
                self.refreshes += 1
                after = self.observe()
                changed = current.changed(after)
                self.history.append(dict(action=cmd.as_written, expected=answer["expect"],
                                         observed="Target moved. No action sent. Reassess the new screen.",
                                         screen_changed=changed))
                if changed:
                    self.recent.clear()
                    self.attempts[signature] -= 1
                current = after
                continue
            if cmd.verb != "wait":
                self.mutations += 1
            after = self.settle(cmd, current)
            changed = current.changed(after)
            if changed:
                self.recent.clear()
            if cmd.verb != "wait" or changed:
                self.last_changed = changed or result.startswith("Verified · ")
            self.history.append(dict(action=cmd.as_written, expected=answer["expect"], observed=result,
                                     screen_changed=changed))
            current = after
        self.finish("Task stopped · Step limit reached")
