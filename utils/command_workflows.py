"""Personal aliases and ordered browser shortcuts. No scripts or nested workflows."""
from __future__ import annotations

from contextlib import closing
import json
import re
import sqlite3

from utils.command_ai import safe_goal
from utils.command_intents import Unavailable, normalized, parse, preview
from utils.command_planner import checked_steps, MAX_STEPS
from utils.config_paths import get_config_dir

MAX_WORKFLOWS = 32


def phrase(text):
    if not isinstance(text, str) or len(text) > 200 or any(ord(c) < 32 for c in text):
        return ""
    words = re.sub(r"[.!?]$", "", normalized(text))
    return re.sub(r"^(run|plan|assist|find), ", r"\1 ", words)


def name_of(value):
    name = normalized(value)
    if (not re.fullmatch(r"[a-z]+(?: [a-z]+){0,4}", name) or len(name) > 36
            or not safe_goal(name) or parse(name)
            or re.search(r"\b(run|plan|then|and|or|assist|find|highlight)\b", name)):
        raise Unavailable("Choose a distinct name of one to five English words, up to 36 letters and spaces.")
    return name


def local_steps(text):
    """Explicit separators only. A single invalid part invalidates the entire request."""
    pieces = re.split(r",? (?:and then|then) ", phrase(text))
    if not 1 <= len(pieces) <= MAX_STEPS:
        raise Unavailable("A plan can have at most five steps.")
    intents = [parse(piece) for piece in pieces]
    if all(intent and not intent.label for intent in intents):
        return checked_steps([intent.action for intent in intents])
    return ()


class Workflows:
    def __init__(self, path=None):
        self.path = path

    def _open(self):
        path = self.path or get_config_dir() / "browser-workflows.sqlite3"
        return sqlite3.connect(path, timeout=.5)

    def _edit(self, change=None):
        try:
            with closing(self._open()) as db, db:
                db.execute("BEGIN IMMEDIATE" if change else "BEGIN")
                db.execute("CREATE TABLE IF NOT EXISTS flows (name TEXT PRIMARY KEY, steps TEXT NOT NULL)")
                if change:
                    change(db)
                rows = db.execute("SELECT name, steps FROM flows ORDER BY name LIMIT ?",
                                  (MAX_WORKFLOWS+1,)).fetchall()
                if len(rows) > MAX_WORKFLOWS:
                    raise Unavailable("Up to 32 workflows. Remove an unused one first.")
                return {name_of(k): checked_steps(json.loads(v)) for k, v in rows}
        except (ValueError, TypeError, AttributeError, OSError, sqlite3.Error):
            raise Unavailable("Could not read or write your workflow library.") from None

    def save(self, name, steps, previous=""):
        name = name_of(name)
        encoded = json.dumps(checked_steps(steps))

        def update(db):
            if previous:
                self._remove(db, previous)
            if db.execute("SELECT 1 FROM flows WHERE name=?", (name,)).fetchone():
                raise Unavailable("Name already taken. Select Edit on the existing workflow.")
            db.execute("INSERT INTO flows VALUES (?,?)", (name, encoded))
        return self._edit(update)

    @staticmethod
    def _remove(db, name):
        if not db.execute("DELETE FROM flows WHERE name=?", (name_of(name),)).rowcount:
            raise Unavailable("Workflow missing. Refresh before editing.")

    def remove(self, name):
        return self._edit(lambda db: self._remove(db, name))

    def list(self):
        return self._edit()

    def lookup(self, text):
        words = phrase(text)
        if words.startswith("run "):
            key = words[4:]
            steps = self.list().get(key)
            if not steps:
                raise Unavailable("Unknown workflow. Say Run followed by its saved name.")
            return steps
        if words.startswith("plan "):
            words = words[5:]
        return local_steps(words)

    def practice(self, text):
        if not text:
            return ""
        try:
            steps = self.lookup(text)
            if steps:
                return " → ".join(x.capitalize() for x in steps)
            from utils.screen_targets import interpret
            from utils.window_intents import desktop_steps, window_command, scoped_control, pointer_request
            from utils.opensky.numbers import command
            sequence = desktop_steps(text)
            if sequence:
                first, rest = sequence
                return " → ".join([first.capitalize(), *(f"{g} {q.description}" for g, q in rest)]) + " · Preview only"
            badge = command(text, False)
            if badge:
                title = {"show": "Show numbers", "hide": "Hide numbers"}.get(badge, f"Click number {badge}")
                return title + " · Preview only"
            window = window_command(text)
            if window:
                return window.caption + " · Preview only"
            control, scope = scoped_control(text)
            gesture, control = pointer_request(control)
            query = interpret(control)
            suffix = (" in " + scope.caption if scope else "") + " · Preview only"
            if scope and parse(control) and control.startswith("scroll "):
                return control.capitalize() + suffix
            if query and (scope or not parse(text)):
                return ("Point to " if query.point else gesture.capitalize() + " ") + query.description + (" under " + query.context if query.context else "") + suffix
            if phrase(text).startswith(("assist ", "plan ", "find ")):
                return "Local preview only · No Google request sent"
            return preview(text)
        except Unavailable as e:
            return str(e)
