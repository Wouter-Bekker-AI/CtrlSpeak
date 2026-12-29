"""Local desktop action checks. Model consent flags can add a review, never waive one."""
from __future__ import annotations

import json
import re
import unicodedata
from urllib.parse import urlsplit

from utils.command_intents import Unavailable
from utils.freefall.draw import asks_for_secret
from utils.screen_privacy import scrub

# Match actual control labels, tooltips and automation IDs, not particular apps or sites.
_CONSEQUENCE = re.compile(
    r"\b(?:pay|buy|purchase|checkout|place (?:order|bid)|billing|credit card|cvv|transfer funds|wire transfer|"
    r"paid subscription|start subscription|subscribe (?:now|to (?:pro|plus|premium|plan))|"
    r"delete|erase|remove permanently|empty (?:recycle|trash)|format|uninstall|destroy|wipe|purge|"
    r"password|passcode|2fa|two factor|otp|secret key|api key|credential|sign ?in|log ?in|"
    r"send(?! to back)|publish|post|submit|upload|share|invite|email now|reply all|forward message|"
    r"make public|commit changes|merge pull request|push changes|"
    r"grant|authorize|authorise|approve|allow|install|connect account|trust (?:app|device)|"
    r"run as administrator|disable protection|factory reset|discard changes|replace file|overwrite|"
    r"remove access|change permissions|sign ?out|log ?out)\b", re.I,
)
_CONFIRM = re.compile(r"^(?:yes|ok|confirm|continue|proceed|accept|agree|apply|done|allow|grant|run|enable|replace)$", re.I)
_TERMINAL = re.compile(
    r"^(?:windows ?terminal|wt|terminal|console ?window ?host|conhost|cmd|command prompt|"
    r"powershell(?:_ise)?|windows powershell|pwsh|bash|wsl|mintty|git bash)(?:\.exe)?$", re.I)
_SEPARATORS = re.compile(r"(?<=[a-z])(?=[A-Z])|[_\W]+")
_ACTIVATORS = frozenset(("return", "space"))
_BUTTONS = frozenset(("button", "menuitem", "checkbox", "hyperlink", "splitbutton"))


def words(text):
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    cleaned = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return " ".join(_SEPARATORS.sub(" ", cleaned).split())


def consequential(text):
    return bool(_CONSEQUENCE.search(words(text)))


def sensitive_control(hit):
    if hit is None or hit.role in ("tabitem", "window", "pane", "document"):
        return False
    if any(consequential(s) for s in (hit.name, hit.help, hit.automation)):
        return True
    return bool(_CONFIRM.fullmatch(words(hit.name)) and consequential(hit.parent))


class SensitiveInstruction(Unavailable):
    """Do not repeat rejected sensitive content in a model retry or local history."""


def reject_sensitive_lines(lines):
    # Inspect the entire response before parsing. A prior malformed line must
    # never result in forwarding a later credential during automatic recovery.
    if any(isinstance(line, str) and scrub(line) != line for line in lines):
        raise SensitiveInstruction("Sensitive content blocked. Handle credentials directly in the app.")


def reject_sensitive_text(cmd):
    if cmd.verb not in ("type", "el_type", "open", "reply", "say", "note", "done"):
        return
    text = cmd.args.get("text") or ""
    if scrub(text) != text or (cmd.verb in ("reply", "say") and asks_for_secret(text)):
        raise SensitiveInstruction("Sensitive content blocked. Handle credentials directly in the app.")
    if cmd.verb == "open" and "://" in text:
        try:
            url = urlsplit(text)
            if url.username is not None or url.password is not None:
                raise SensitiveInstruction("Account information is not allowed in an address.")
        except ValueError:
            raise SensitiveInstruction("Invalid web address.") from None


def chord(cmd):
    if cmd.verb != "press":
        return frozenset(), ""
    keys = tuple(str(k).strip().lower() for k in cmd.args.get("keys", ()))
    mods = frozenset(m.removeprefix("right") for m in keys[:-1])
    return mods, keys[-1] if keys else ""


def activation(cmd):
    mods, primary = chord(cmd)
    return primary in _ACTIVATORS and not mods


def shortcut_review(cmd, goal):
    mods, key = chord(cmd)
    if not key:
        return False
    if (key == "return" and ("control" in mods or consequential(goal))
            or key == "s" and "option" in mods):
        return True
    if ((key == "d" and "control" in mods) or (key == "delete" and "shift" in mods)):
        return consequential(goal)
    if key == "forwarddelete":
        return "shift" in mods or consequential(goal)
    if (key == "v" and "control" in mods) or (key == "insert" and "shift" in mods):
        return not re.search(r"\b(?:paste|clipboard|insert copied|copy and)\b", goal, re.I)
    if key == "x" and "control" in mods:
        return not re.search(r"\bcut\b", goal, re.I)
    if key == "f4" and mods == {"option"}:
        return not re.search(r"\b(close|quit|exit)\b", goal, re.I)
    return False


def environment_review(cmd, target, focus=None, focused_hit=None):
    """Recheck the live destination. A model cannot consent on the user's behalf."""
    app = str(getattr(target, "app", "") or "").strip()
    if cmd.verb == "open":
        return bool(_TERMINAL.fullmatch(cmd.args.get("text", "").strip()))
    if cmd.verb not in ("press", "type", "el_type"):
        return False
    mods, key = chord(cmd)
    if _TERMINAL.fullmatch(app):
        return (cmd.verb in ("type", "el_type") or key in ("return", "insert")
                or ("control" in mods and key == "v") or (not mods and len(key) == 1))
    if (key == "d" and "control" in mods and app.casefold().removesuffix(".exe") in ("explorer", "file explorer")):
        return True
    if key == "forwarddelete" and focus and focus[1] not in ("edit", "document", "combobox"):
        return True
    if activation(cmd):
        if focused_hit:
            return sensitive_control(focused_hit)
        return bool(focus and focus[1] in _BUTTONS)
    return False


def review_text(cmd, hit, target):
    """Return plain local UI copy without placing form contents or URL parameters in logs."""
    app = scrub(str(getattr(target, "app", "") or "the foreground app"))
    app = " ".join(app.split())[:42]
    if cmd.verb == "open":
        name = cmd.args["text"]
        url = urlsplit(name if "://" in name else "//" + name if "." in name else "")
        host = url.hostname
        action = ("Open website · " + host if host else "Open " + name)
    elif cmd.verb in ("type", "el_type"):
        text = cmd.args["text"]
        if _TERMINAL.fullmatch(app):
            literal = json.dumps(text, ensure_ascii=True)
            if len(literal) > 100:
                raise Unavailable("This terminal command is too long to review. Enter it directly.")
            action = "Type in terminal · " + literal
        else:
            action = "Enter " + str(len(text)) + " characters"
    elif cmd.verb == "press":
        names = {"control": "Ctrl", "option": "Alt", "return": "Enter", "forwarddelete": "Delete"}
        action = "Press " + " + ".join(names.get(k, k.title()) for k in cmd.args["keys"])
    else:
        action = {"drag": "Drag", "double": "Double-click", "window": "Change window",
                  "scroll": "Scroll", "el_focus": "Focus"}.get(cmd.verb, "Click")
    if hit and not _TERMINAL.fullmatch(app):
        caption = scrub(hit.name or hit.help or hit.automation or "visual target")
        action += " · " + " ".join(caption.split())[:86]
    return scrub(action)[:150] + "  ·  " + app
