"""Resolve a spoken description against live elements, never a catalogue of sites."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from utils.freefall.labels import _clean_text
import re
import unicodedata

from utils.command_intents import Unavailable, normalized
from utils.task_permissions import sensitive_control


@dataclass(frozen=True)
class Query:
    description: str
    role: str = ""
    point: bool = False
    browser: bool = False
    visual: bool = False
    context: str = ""
    relation: str = ""
    position: str = ""
    icon: bool = False
    desired: bool | None = None


@dataclass(frozen=True)
class Hit:
    window: object
    role: str
    name: str
    rect: tuple[int, int, int, int]
    identity: str
    source: str = "Windows"
    selected: bool = False
    parent: str = ""
    state: bool | None = None
    method: str = ""
    suggestion: bool = False
    raw_name: str | None = None
    automation: str = ""
    help: str = ""
    owner: str = ""
    sibling: int = 0
    depth: int = 0
    layer: str = ""
    actions: tuple = ()
    anonymous: bool = False
    raw_parent: str = ""
    focused: bool = False
    previous_tab: Hit | None = field(default=None, repr=False, compare=False)

    @property
    def center(self):
        x, y, w, h = self.rect
        return x + w // 2, y + h // 2

    @property
    def caption(self):
        name = " ".join(self.name.split())[:72]
        app = getattr(self.window, "app", "")
        context = self.parent.split(" / ")[-1][:32] if self.parent else app
        return f"{context} · {name}" if context else name

    @property
    def needs_review(self):
        return (self.suggestion or self.source == "Gemini" or sensitive_control(self) or (self.role != "tabitem" and
                bool(_SENSITIVE.search(" ".join((self.name, self.help, self.automation))))))


# Scope describes the kind of gesture, never the names of potential targets.
_VERB = re.compile(
    r"^(?:(?:hey |okay |ok )?(?:ctrl ?speak |assistant )?)?"
    r"(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:(?:look at|in|on|check|look in|go to) (?:my |the |this )?"
    r"(?P<context>browser(?: window)?|screen|window|app|chrome|edge|firefox)(?: and)? )?"
    r"(?P<verb>click(?: on)?|press|tap(?: on)?|choose|select|open|activate|jump to|go (?:to|back to)|"
    r"switch (?:to|over to|back to)|take me to|bring up|point (?:at|to)|show me|locate|highlight|find)"
    r" (?:on )?(?:the |my )?(?P<what>.+)$")
_REJECT = re.compile(r"\b(?:don't|don’t|do not|not|never|cancel|except|instead|without|unless|then|"
                     r"stop|ignore|before|after|or click|and (?:go|click|press|tap|select|open|type))\b")
_SENSITIVE = re.compile(r"\b(?:send|delete|remove|pay|buy|purchase|order|post|share|publish|submit|transfer|"
                        r"confirm|authorize|allow|accept|install|run|reset|erase|overwrite|subscribe|"
                        r"checkout|sign in|log in|password|sign out|close|disconnect|place bid|save|discard)\b", re.I)
_ROLES = {"tab": "tabitem", "button": "button", "link": "hyperlink", "menu item": "menuitem",
          "checkbox": "checkbox", "check box": "checkbox", "field": "edit", "text box": "edit",
          "drop down": "combobox", "dropdown": "combobox", "combo box": "combobox",
          "slider": "slider", "document": "document", "image": "image", "list item": "listitem",
          "radio button": "radiobutton", "text field": "edit", "input": "edit", "icon": "icon"}
_KIND = "|".join(_ROLES)
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_DIGITS = "zero one two three four five six seven eight nine".split()


def interpret(text):
    if not isinstance(text, str) or len(text) > 260 or any(ord(c) < 32 for c in text):
        return None
    words = normalized(re.sub(r"[,;]+", " ", text)).strip(" .!?").removesuffix(" please")
    if not words:
        return None
    desired = None
    toggle = re.fullmatch(r"(?:(?:can|could|would) you )?(?:please )?(?:(turn|switch) (on|off) (.+)|(?:turn|switch) (.+) (on|off)|(check|uncheck|enable|disable) (.+))", words)
    if toggle:
        desired = (toggle[2] or toggle[5] or toggle[6]) in ("on", "check", "enable")
        words = "click " + (toggle[3] or toggle[4] or toggle[7])
    m = _VERB.fullmatch(words)
    if not m or _REJECT.search(m["what"]):
        return None
    point = m["verb"] in ("highlight", "show me", "locate", "find", "point at", "point to")
    label = m["what"].strip(" '\"“”")
    browser = (m["context"] or "") not in ("", "screen", "window", "app")
    if re.search(r" (?:in|on) (?:my |the )?(?:browser(?: window)?|chrome|edge|firefox)$", label):
        label = re.sub(r" (?:in|on) (?:my |the )?(?:browser(?: window)?|chrome|edge|firefox)$", "", label)
        browser = True
    label = label.replace("drop-down", "dropdown")
    context = relation = position = ""
    corner = re.fullmatch(r"(.+?) (?:at|on|in|near) (?:the )?((?:top|bottom)[ -](?:left|right))(?: corner)?", label)
    if corner:
        label, position = corner.groups()
        position = position.replace("-", " ")
    owner = re.fullmatch(r"(.+?) (under|within|inside|beneath|next to|beside|above|below|left of|right of|to the left of|to the right of) (?:the )?(.+)", label)
    if owner:
        label, relation, context = owner.groups()
        relation = relation.removeprefix("to the ")
        context = re.sub(r" (?:panel|section|group|toolbar)$", "", context)
    kind = ""
    pre = re.fullmatch(r"(" + _KIND + r") (?:called |named |for |that says |labelled |labeled |with )?(.+)", label)
    post = re.fullmatch(r"(.+?) (?:browser )?(" + _KIND + r")", label)
    if label in _ROLES and (context or position):
        kind = label
    elif post:
        label, kind = post.groups()
    elif pre:
        kind, label = pre.groups()
    label = label.strip(" '\"“”")
    if not label or label in ("it", "that", "this", "here", "there", "something", "everything", "anything"):
        return None
    return Query(label, _ROLES.get(kind, "") if kind != "icon" else "", point, browser,
                 context=context, relation=relation, position=position, icon=kind == "icon", desired=desired)


def tokens(text):
    value = unicodedata.normalize("NFKC", text).casefold()
    words = re.findall(r"[^\W\d_]+|\d+", value, re.UNICODE)
    result = []
    while words:
        word = words.pop(0)
        if word in _TENS:
            number = 20 + 10 * _TENS.index(word)
            if words and words[0] in _DIGITS[1:]:
                number += _DIGITS.index(words.pop(0))
            word = str(number)
        result.append(word)
    return result


def _inside(context, parent):
    requested = tokens(context)
    if not requested:
        return False
    for group in parent.split(" / "):
        path = tokens(group)
        if any(path[i:i+len(requested)] == requested for i in range(len(path))):
            return True
    return False


def suggestions(query, rows):
    """Near matches are proposals. Even a unique proposal needs a user choice."""
    label = " ".join(tokens(query.description))
    if len(label) < 5 or query.context or query.visual or query.position:
        return []
    result = []
    for hit in rows:
        if hit.role in ("text", "custom") or (query.role and query.role != hit.role):
            continue
        actual = " ".join(tokens(hit.name))
        if len(actual) < 5 or abs(len(actual)-len(label)) > 3:
            continue
        similarity = SequenceMatcher(None, label, actual, autojunk=False).ratio()
        if .8 <= similarity < 1.:
            result.append((similarity, replace(hit, suggestion=True)))
    result.sort(key=lambda item: -item[0])
    return [hit for score, hit in result[:4]]


def _match(query, hit):
    if query.context and not _inside(query.context, hit.parent):
        return 0
    if query.role and hit.role != query.role:
        return 0
    requested, actual = tokens(query.description), tokens(hit.name)
    key = "".join(requested)
    if not key or not actual:
        return 0
    if key == "".join(actual):
        return 100
    # Tabs often include a document title, notification count and site name.
    # Match whole adjacent words, never a substring of another word.
    if hit.role == "tabitem" and len(key) >= 2:
        for i in range(len(actual)):
            chunk = ""
            for word in actual[i:]:
                chunk += word
                if chunk == key:
                    return 80
                if len(chunk) >= len(key):
                    break
    return 0


def matches(query, rows):
    if not rows:
        return []
    scored = [(score, h) for h in rows if (score := _match(query, h))]
    top = max((s for s, h in scored), default=0)
    unique = {}
    for score, hit in scored:
        if score != top:
            continue
        # UIA can expose both a button and its own Text child.
        x, y = hit.center
        if hit.role == "text" and any(s == top and other.role != "text" and other.window == hit.window
                and other.rect[0] <= x < other.rect[0]+other.rect[2]
                and other.rect[1] <= y < other.rect[1]+other.rect[3] for s, other in scored):
            continue
        unique[(hit.window, hit.center)] = hit
    return list(unique.values())


def from_rows(window, rows):
    hits = []
    for row in rows:
        x, y, w, h = row["rect"]
        if not all(type(v) is int for v in (x,y,w,h)) or not (2 < w <= 32768 and 2 < h <= 16384):
            continue
        if not row["id"]:
            continue
        auto = row.get("automation") or ""
        help_text = _clean_text(row.get("help")) or ""
        title = _clean_text(row["name"])
        hint = re.sub(r"(?<=[a-z])(?=[A-Z])|[._-]+", " ", auto)
        name = title or help_text or _clean_text(hint)
        if not name:
            if row["role"] in ("text", "custom", "group", "toolbar", "menubar", "document"):
                continue
            name = "Unlabelled " + row["role"]
        hits.append(Hit(window, row["role"], name, (x,y,w,h), row["id"],
                        focused=bool(row.get("focused")),
                        selected=bool(row.get("selected")), parent=_clean_text(row.get("parent")) or "",
                        method=row.get("method", ""), state=row.get("state"),
                        raw_name=row["name"], raw_parent=row.get("parent") or "",
                        automation=auto, help=help_text, owner=row.get("owner") or "",
                        sibling=row.get("sibling", 0), depth=row.get("depth", 0),
                        layer=row.get("layer", ""), actions=tuple(row.get("actions") or ()),
                        anonymous=not bool(title or help_text or _clean_text(hint))))
    # The initial snapshot already contains the selected tab. Avoid starting a
    # second UIA process before every tab click just to read the same state.
    selected = {}
    for hit in hits:
        if hit.role == "tabitem" and hit.selected:
            selected[hit.owner] = None if hit.owner in selected else hit
    return [replace(h, previous_tab=selected[h.owner])
            if h.role == "tabitem" and not h.selected and selected.get(h.owner) else h for h in hits]


def ocr_matches(window, query, lines, origin):
    """Group adjacent OCR words into the requested phrase, not the whole text line."""
    key = "".join(tokens(query.description))
    if not key:
        return []
    hits = []
    for i, line in enumerate(lines):
        for j in range(len(line)):
            word_key, boxes = "", []
            for word in line[j:]:
                word_key += "".join(tokens(word["text"]))
                boxes.append(word["rect"])
                if not key.startswith(word_key):
                    break
                if word_key == key:
                    x = min(b[0] for b in boxes)
                    y = min(b[1] for b in boxes)
                    w = max(b[0]+b[2] for b in boxes)-x
                    h = max(b[1]+b[3] for b in boxes)-y
                    if w > 2 and h > 2:
                        rect = (x+origin[0],y+origin[1],w,h)
                        hits.append(Hit(window, "text", query.description, rect, f"{i}/{j}", "OCR"))
                    break
    return hits
