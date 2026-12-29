"""Read-only, user-paced walkthroughs. No desktop input adapters in this module."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from utils import annotations
from utils.command_intents import Unavailable
from utils.freefall.draw import asks_for_secret, strip_links
from utils.screen_privacy import scrub

MAX_GUIDE_STEPS = 24
GUIDE_TTL = 900
_PREFIX = re.compile(
    r"^(?:(?:please|can you|could you|would you)\s+)*(?:guide me(?: through| to)?|"
    r"show me (?:where(?: to click)?|how)(?: to)?|walk me through|teach me(?: how)?(?: to)?|"
    r"how (?:do|can|would) I|guide:)(?:[\s,:-]+|$)", re.I,
)
_END = {"end guide", "stop guide", "exit guide", "close guide", "end walkthrough", "stop guiding"}
_BACK = {"previous step", "back one step", "go back one step", "go back a step"}
_SENSITIVE = re.compile(
    r"\b(?:passwords?|passcodes?|passphrases?|private keys?|recovery phrases?|"
    r"(?:verification|one[- ]time|security|login|sms|2fa) codes?|api keys?|cvv|"
    r"wire (?:money|funds)|disable (?:security|antivirus)|paste into (?:a )?terminal)\b|"
    r"https?://|www\.", re.I,
)


def guide_goal(text):
    cleaned = " ".join(str(text or "").split())
    match = _PREFIX.match(cleaned)
    return cleaned[match.end():].strip() if match else None


def guide_control(words):
    if words in _END:
        return "end"
    if words in _BACK:
        return "back"
    return ""


def clean_hint(text):
    value = " ".join(str(text or "").split())
    if not value or len(value) > 600 or scrub(value) != value or asks_for_secret(value) or _SENSITIVE.search(value):
        raise Unavailable("I can’t show this instruction. Check the app yourself or end the guide.")
    return strip_links(value)


@dataclass(frozen=True)
class Hint:
    text: str
    complete: bool = False


@dataclass
class Guide:
    """Only text is retained between turns. Never replay a prior ID, pixel or image."""
    goal: str
    provider: str
    updated: float
    hints: list[Hint] = field(default_factory=list)
    cursor: int = -1
    touched: bool = False
    notice: str = ""

    @property
    def text(self):
        return self.hints[self.cursor].text if self.cursor >= 0 else ""

    @property
    def complete(self):
        return self.cursor >= 0 and self.hints[self.cursor].complete

    def snapshot(self):
        return dict(guideActive=True, guideStep=self.cursor + 1, guideCount=len(self.hints),
                    guideComplete=self.complete, guideTouched=self.touched,
                    guideAtLimit=len(self.hints) >= MAX_GUIDE_STEPS, guideNotice=self.notice)

    def context(self, *, refresh=False):
        return dict(mode="show_only", original_goal=self.goal, next_step=max(1, self.cursor + (1 if refresh else 2)),
                    user_clicked_highlight=self.touched,
                    previous_hints=[h.text for h in self.hints[:self.cursor+1][-4:]])

    def move(self, direction, now):
        cursor = self.cursor + direction
        if not 0 <= cursor < len(self.hints):
            return False
        self.cursor, self.updated = cursor, now
        self.touched = False
        self.notice = "Previous hint · Check screen for an updated highlight."
        return True

    def add(self, hint, now, *, refresh=False):
        if self.cursor >= 0 and (refresh or hint == self.hints[self.cursor]):
            self.hints[self.cursor] = hint
            del self.hints[self.cursor + 1:]
        else:
            if len(self.hints) >= MAX_GUIDE_STEPS:
                raise Unavailable("Guide limit reached. End this guide to start a new one.")
            # An explicit steering request from an earlier hint branches here.
            del self.hints[self.cursor + 1:]
            self.hints.append(hint)
            self.cursor += 1
        self.updated = now
        self.touched, self.notice = False, ""


def resolve_hint(command, answer, view):
    """Turn one response into text plus a visual. No action can cross into execution."""
    if answer.get("steps") or answer.get("review"):
        raise Unavailable("The guide needs a single safe instruction. No input sent.")
    verb, args = command.verb, command.args
    if verb == "done":
        evidence = clean_hint(args.get("text"))
        if not view.corroborates(evidence):
            raise Unavailable("I couldn’t verify the result on this screen. Choose Check screen.")
        return Hint("Visible on screen · " + evidence, complete=True), []
    if verb in ("el_step", "step"):
        item = annotations.from_freefall_command(command, view)
        message = clean_hint(args.get("label"))
        item["text"] = message
    elif verb == "el_press":
        # A click-shaped suggestion is a hint only. The user owns every click.
        hit = view.hits.get(args.get("el"))
        if not hit or hit.anonymous or not hit.name or hit.role in ("edit", "document", "combobox"):
            raise Unavailable("No clear target to highlight. Try Check screen.")
        message = clean_hint("Select “" + hit.name + "”.")
        item = dict(kind="box", element=args["el"], text=hit.name)
    elif verb in ("reply", "say"):
        message = clean_hint(args.get("text"))
        item = next((m for m in answer.get("annotations", []) if m.get("kind") != "clear"), None)
        if not item:
            return Hint(message), []
        item = dict(item)
    else:
        raise Unavailable("Guide mode never runs actions. Ask for a single step or choose Check screen.")
    element = item.get("element")
    if element:
        hit = view.hits.get(element) if type(element) is int else None
        if not hit or hit.needs_review or not getattr(hit, "rect", None):
            raise Unavailable("This control is unavailable or needs review. No input sent.")
    elif not view.prompt.get("image_size"):
        raise Unavailable("The guide needs a visible control on this screen.")
    label = clean_hint(item.get("text") or message)
    brief = label[:53].rstrip() + "…" if len(label) > 54 else label
    item.update(id="guide", text=brief, arrow=True, color="blue")
    return Hint(message), [item]
