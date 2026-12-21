"""Parse a window description, separately from the control it contains."""
from __future__ import annotations

from dataclasses import dataclass
import re

from utils.command_intents import normalized


@dataclass(frozen=True)
class Scope:
    name: str = ""
    screen: str = ""

    @property
    def caption(self):
        what = self.name or ("window" if self.screen else "active window")
        return what + (" on display " + self.screen if self.screen else "")


@dataclass(frozen=True)
class WindowCommand:
    action: str
    source: Scope
    destination: str = ""
    placement: str = ""

    @property
    def caption(self):
        return " ".join(filter(None, (self.action.capitalize(), self.source.caption,
                         "to display " + self.destination if self.destination else "", self.placement)))


_NUMBERS = "one two three four five six seven eight nine ten".split()
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
_ID = r"(?:\d{1,2}|" + "|".join(_NUMBERS + _ORDINALS) + ")"
_POSITION = r"(?:left(?:most| hand)?|right(?:most| hand)?|top|bottom|upper|lower|main|primary|secondary|other|next|previous|middle|center|centre)"
_SCREEN = (r"(?:screen|monitor|display)(?: number)? (?:# ?)?(?:" + _ID + "|" + _POSITION + ")"
           r"|(?:" + _ID + "|" + _POSITION + r") (?:screen|monitor|display)")
_ON = re.compile(r"(?:^| (?:on|in|from|of) )(?:(?:the|my) )?(" + _SCREEN + r")$")
_PREFIX = re.compile(r"^(?:(?:hey |okay )?(?:ctrl ?speak |assistant ))?(?:(?:can|could|would|will) you )?(?:please )?")
_BLOCK = re.compile(r"\b(?:do not|don't|don’t|not|never|cancel|except|instead|unless|without|then|"
                    r"and (?:move|click|press|close|open|type|switch|minimi[sz]e|maximi[sz]e))\b")
_GESTURE = (r"(?:double[ -]click|right[ -]click|click|tap|select|choose|press|highlight|point (?:at|to)|"
            r"show me|find|locate|scroll (?:up|down))")
_WINDOW = re.compile(
    r"^(?P<verb>minimi[sz]e|maximi[sz]e|restore|focus(?: on)?|activate|bring up|bring|"
    r"move|snap|put|send|shift|switch to|go to|show)(?: (?P<subject>.+))?$")


def _words(text):
    if not isinstance(text, str) or len(text) > 260 or any(ord(x) < 32 for x in text):
        return ""
    clean = normalized(re.sub(r"[,;]+", " ", text)).strip(" .!?").removesuffix(" please")
    clean = re.sub(r"^(?:i (?:want|need) you to|would you mind|please could you) ", "", clean)
    clean = re.sub(r"^(?:okay |ok )?(?:could|can|would|will) you (?:please )?", "", clean)
    return _PREFIX.sub("", clean).strip()


def _screen(value):
    value = re.sub(r"\b(?:screen|monitor|display|number|hand)\b|#", "", value).strip()
    for values in (_NUMBERS, _ORDINALS):
        if value in values:
            return str(values.index(value) + 1)
    return {"main": "primary", "rightmost": "right", "leftmost": "left",
            "upper": "top", "lower": "bottom", "middle": "center", "centre": "center"}.get(value, value)


def _scope(words):
    words = re.sub(r"^(?:my|the) ", "", words.strip())
    screen = ""
    match = _ON.search(words)
    if match:
        screen = _screen(match[1])
        words = words[:match.start()].strip()
    words = re.sub(r"^(?:window|app|application) (?:called|named|titled|for) ", "", words)
    words = re.sub(r"(?:^| )(?:window|app|application)$", "", words).strip(" '\"“”")
    if words in ("current", "active", "this", "this one", "foreground"):
        words = "this"
    if words in ("it", "that", "that one"):
        words = "" if screen else "it"
    return Scope(words, screen)


def _destination(words):
    words = re.sub(r"^(?:the |my )?", "", words)
    display = re.fullmatch(_SCREEN, words)
    if display:
        return _screen(display[0]), ""
    match = re.fullmatch(r"(left|right|top|bottom|middle|centre|center)(?: hand)?(?: half| side)?"
                         r"(?: (?:of|on) (?:(?:the|my) )?(.+))?", words)
    if not match:
        return None
    where = match[2] or ""
    if where in ("screen", "display", "monitor", "current screen"):
        where = ""
    if where and not re.fullmatch(_SCREEN, where):
        return None
    return _screen(where), _screen(match[1])


def window_command(text):
    words = _words(text)
    if not words or _BLOCK.search(words):
        return None
    resize = re.fullmatch(r"(?:make|resize) (.+?) (?:a little |a bit |slightly |somewhat )?(bigger|larger|wider|smaller|narrower)", words)
    if resize:
        if re.fullmatch(r"(?:(?:the|this|my) )?(?:text|font|print|letters|writing|text size|font size)", resize[1]):
            return None
        return WindowCommand("resize", _scope(resize[1]), placement=resize[2])
    m = _WINDOW.fullmatch(words)
    if not m:
        return None
    verb, subject = m["verb"].replace("ise", "ize"), m["subject"] or ""
    if verb in ("move", "put", "snap", "send", "shift"):
        if subject in ("to next tab", "to previous tab"):
            return None
        match = re.fullmatch(r"(?:(.*?) )?(?:over )?(?:to|onto|into) (.+)", subject) or re.fullmatch(r"(?:(.*?) )?on (.+)", subject)
        if match:
            subject, dest = match[1] or "", match[2]
        elif verb in ("snap", "move") and re.search(r"(?:^| )(?:left|right|up|down|center|centre)$", subject):
            subject, _, dest = subject.rpartition(" ")
            dest = {"up": "top", "down": "bottom"}.get(dest, dest)
        else:
            return None
        destination = _destination(dest)
        if destination is None:
            return None
        return WindowCommand("move", _scope(subject), *destination)
    if verb == "switch to" and not re.search(r"\b(?:tabs?|next|previous)\b", subject):
        return WindowCommand("focus", _scope(subject))
    if verb in ("switch to", "go to", "show"):
        if not re.search(r"\b(?:window|app|application|screen|monitor|display)\b", subject) or subject.startswith("me "):
            return None
    if verb == "bring":
        if not re.search(r" (?:to (?:the )?front|up|forward)$", subject):
            return None
        subject = re.sub(r" (?:to (?:the )?front|up|forward)$", "", subject)
    verb = verb if verb in ("minimize", "maximize", "restore") else "focus"
    return WindowCommand(verb, _scope(subject))


def scoped_control(text):
    """Keep application names open-ended. An explicit scope must never be discarded."""
    words = _words(text)
    if not words:
        return text, None
    match = re.fullmatch(r"(?:in|on|inside|look at|go to|switch to) (.+?) (?:and )?(" + _GESTURE + r"(?: .*)?)", words)
    if match and not _BLOCK.search(match[1]) and not _BLOCK.search(match[2]):
        scope = _scope(match[1])
        if scope.name == "browser" and not scope.screen:
            return text, None  # Keep the existing multi-browser tab search.
        return match[2], scope
    if _BLOCK.search(words) or not re.match(_GESTURE + r"\b", words):
        return text, None
    monitor = _ON.search(words)
    suffix = ""
    if monitor:
        words, suffix = words[:monitor.start()], " on " + monitor[1]
    match = re.fullmatch(r"(.+?) in (.+)", words)
    if not match:
        match = re.fullmatch(r"(.+? .+?) on (.+ (?:window|app|application))", words)
    if match and re.fullmatch(r"(?:the )?(?:top|bottom)[ -](?:right|left)(?: corner)?", match[2]):
        return text, None
    if match and not match[1].endswith("sign"):
        scope = _scope(match[2] + suffix)
        if scope.name == "browser" and not scope.screen:
            return text, None
        return match[1], scope
    if suffix:
        return words, _scope(suffix.strip().removeprefix("on "))
    return text, None


def desktop_steps(text):
    """Resolve all clauses before starting. Reinspect the same app after each step."""
    from utils.screen_targets import interpret
    from utils.opensky.numbers import command
    pieces = re.split(r" (?:and )?then ", _words(text))
    if not 2 <= len(pieces) <= 5:
        return None
    first, *rest = pieces
    task = window_command(first)
    if task:
        if task.action not in ("focus", "maximize", "restore", "move", "resize"):
            return None
    else:
        start = interpret(first)
        if not start or start.point or start.role not in ("tabitem", "checkbox", "listitem", "radiobutton", "menuitem"):
            return None
    steps = []
    for i, clause in enumerate(rest):
        control, scope = scoped_control(clause)
        if scope or command(control, False) is not None:
            return None
        gesture, control = pointer_request(control)
        query = interpret(control)
        if not query or query.browser or window_command(clause):
            return None
        if i < len(rest)-1 and (query.point or gesture != "click"):
            return None
        steps.append(("point" if query.point else gesture, query))
    return first, tuple(steps)


def pointer_request(text):
    words = _words(text)
    match = re.fullmatch(r"(double|right)[ -]click (.+)", words)
    if match:
        return match[1]+" click", "click "+match[2]
    return "click", text
