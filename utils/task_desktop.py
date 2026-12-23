"""Local adapters for Freefall actions. Never pass planner text to a shell."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlsplit

from utils import command_desktop, desktop_windows, screen_vision, screen_windows as win
from utils.command_intents import Unavailable
from utils.freefall.elements import parse_table
from utils.freefall.gate import diff_score, downscale, thumbnail
from utils.freefall.observation import diff_box
from utils.freefall.open_links import instant_link, link_error
from utils.screen_context import interactive, reading_order
from utils.screen_targets import Hit
from utils.window_intents import Scope, WindowCommand

BROWSERS = {"chrome": "chrome.exe", "edge": "msedge.exe", "firefox": "firefox.exe",
            "brave": "brave.exe", "vivaldi": "vivaldi.exe", "opera": "opera.exe"}
BLOCKED = re.compile(r"\b(cmd|command prompt|powershell|pwsh|terminal|regedit|registry editor|"
                     r"run as administrator|windows script host|wscript|cscript|developer tools|"
                     r"devtools|bash|wsl|python|ssh|console|credentials|password manager)\b", re.I)
KEYS = {("return",): (13,), ("shift", "return"): (16, 13), ("tab",): (9,), ("shift", "tab"): (16, 9),
        ("escape",): (27,), ("space",): (32,), ("delete",): (8,), ("forwarddelete",): (46,),
        ("f5",): (116,), ("up",): (38,), ("down",): (40,), ("left",): (37,), ("right",): (39,),
        ("pageup",): (33,), ("pagedown",): (34,), ("home",): (36,), ("end",): (35,),
        ("control", "a"): (17, 65), ("control", "c"): (17, 67), ("control", "v"): (17, 86),
        ("control", "x"): (17, 88), ("control", "z"): (17, 90), ("control", "y"): (17, 89),
        ("control", "shift", "z"): (17, 16, 90), ("control", "f"): (17, 70), ("control", "l"): (17, 76),
        ("control", "t"): (17, 84), ("control", "w"): (17, 87), ("control", "shift", "t"): (17, 16, 84),
        ("control", "s"): (17, 83), ("control", "n"): (17, 78), ("control", "tab"): (17, 9),
        ("control", "shift", "tab"): (17, 16, 9), ("control", "+"): (17, 187),
        ("control", "="): (17, 187), ("control", "-"): (17, 189), ("control", "0"): (17, 48),
        ("option", "left"): (18, 37), ("option", "right"): (18, 39)}


def same(a, b):
    return bool(a and b and (a.pid, a.hwnd) == (b.pid, b.hwnd))


@dataclass
class View:
    target: object
    bounds: tuple
    table: object
    hits: dict
    prompt: dict
    image: object
    windows: tuple

    def changed(self, other):
        if not same(self.target, other.target) or self.prompt["controls"] != other.prompt["controls"]:
            return True
        if self.image is None or other.image is None:
            return False
        return diff_box(self.image, other.image)[0] > .002

    def corroborates(self, evidence):
        """Require a quotation in the last observation before reporting a result."""
        def words(text):
            return " ".join(re.findall(r"\w+", text.casefold()))
        needle = words(evidence)
        if not needle:
            return False
        labels = [self.prompt.get("app", ""), *self.prompt.get("local_ocr", [])]
        labels.extend(el["label"] for el in self.prompt["controls"]
                      if el["role"] != "tabitem" or el.get("selected_or_on") is not False)
        def contains(label):
            return " " + needle + " " in " " + words(label) + " "
        if any(map(contains, labels)):
            return True
        if self.image is not None and self.prompt.get("image_size") and "local_ocr" not in self.prompt:
            try:
                return any(contains(" ".join(w["text"] for w in line))
                           for line in screen_vision.read_text(self.image))
            except Unavailable:
                pass
        return False

    def check_pixels(self, *points):
        """Compare each intended contact point with the frame the planner saw."""
        if not self.prompt.get("image_size") or self.image is None or win.bounds(self.target) != self.bounds:
            raise win.StaleTarget("The visual target changed.")
        current = downscale(screen_vision.capture(self.bounds), 1440)
        if current.size != self.image.size:
            raise win.StaleTarget("Window size changed.")
        for x, y in points:
            self.pixel(x, y)
            box = (x-16, y-16, x+16, y+16)
            if diff_score(thumbnail(self.image.crop(box)), thumbnail(current.crop(box))) > 4:
                raise win.StaleTarget("The visual target changed.")

    def pixel(self, x, y):
        if not self.prompt.get("image_size") or self.image is None:
            raise Unavailable("A visual point needs a current image.")
        l, t, r, b = self.bounds
        if not (0 <= x < self.image.width and 0 <= y < self.image.height):
            raise Unavailable("Point outside the image.")
        return l + int((x+.5)*(r-l)/self.image.width), t + int((y+.5)*(b-t)/self.image.height)


def table_for(sequence, box, rows, goal):
    l, t, r, b = box
    words = set(re.findall(r"\w{3,}", goal.casefold()))
    def priority(h):
        relevant = bool(words.intersection(re.findall(r"\w+", h.name.casefold())))
        return (not bool(h.layer), not h.focused, not relevant, not interactive(h), reading_order(h))
    hits, records = {}, []
    for hit in sorted(rows, key=priority):
        x, y, width, height = hit.rect
        if not (l <= hit.center[0] < r and t <= hit.center[1] < b):
            continue
        # Keep provider context separate from raw values, paths and native identities.
        if hit.role in ("edit", "document", "combobox") and hit.raw_name is None:
            name = hit.help or hit.role
        else:
            name = hit.name if hit.raw_name != "" or hit.help else hit.role
        n = len(hits)+1
        hits[n] = hit
        records.append(dict(n=n, role=hit.role, title=name[:80], x=x-l, y=y-t, w=width, h=height,
                            layer=hit.layer, ancestor=hit.parent.split(" / ")[-1][:40]))
        if n == 150:
            break
    table = parse_table(dict(table=str(sequence), frame_seq=sequence, frame=[r-l, b-t], elements=records))
    lines = []
    for n in table.elements:
        el, hit = table.get(n), hits[n]
        item = dict(id=n, role=hit.role, label=el.get("title", ""))
        item["center_percent"] = [round(100*(hit.center[0]-l)/(r-l)), round(100*(hit.center[1]-t)/(b-t))]
        if hit.focused:
            item["focused"] = True
        if el.get("ancestor"):
            item["group"] = el["ancestor"]
        if hit.state is not None:
            item["selected_or_on"] = hit.state
        if hit.layer:
            item["layer"] = hit.layer
        if hit.actions:
            item["actions"] = hit.actions
        lines.append(item)
    return table, hits, lines


def observe(sequence, target, goal, share_image, valid, *, ocr=False):
    if not valid():
        raise Unavailable("Task interrupted.")
    apps, _ = desktop_windows.inventory(target)
    names = list(dict.fromkeys(row.target.app for row in apps))[:36]
    if not target or BLOCKED.search(target.app):
        table, _, _ = table_for(sequence, (0, 0, 1, 1), [], goal)
        return View(target, (), table, {}, dict(app="", open_apps=names, controls=[]), None, tuple(apps))
    box = win.bounds(target)
    try:
        rows = win.elements(target)
    except win.ReadFailed:
        rows = []
    rows = [h for h in rows if win.visible(target, h.center)]
    if not valid() or not same(command_desktop.foreground(), target):
        raise Unavailable("Window changed during inspection.")
    table, hits, lines = table_for(sequence, box, rows, goal)
    prompt = dict(app=target.app, open_apps=names, controls=lines)
    try:
        image = downscale(screen_vision.capture(box), 1440)
    except OSError:
        image = None
    if image and share_image:
        prompt["image_size"] = list(image.size)
    if image and (ocr or not lines):
        try:
            text = screen_vision.read_text(image)
            prompt["local_ocr"] = [" ".join(w["text"] for w in line)[:128] for line in text[:36]]
        except Unavailable:
            pass
    return View(target, box, table, hits, prompt, image, tuple(apps))


def _browser_exe(app):
    import winreg
    name = BROWSERS.get(app.casefold())
    if not name:
        return None
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = "Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\" + name
            path = Path(winreg.QueryValue(root, key).strip('"'))
            if path.is_absolute() and path.name.casefold() == name and path.is_file():
                return str(path)
        except OSError:
            pass
    return None


def _installed(name, valid):
    """Resolve an exact Windows Start menu display name to its OS-provided app ID."""
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = ("[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
              "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress")
    try:
        proc = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
                              timeout=8, capture_output=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        rows = json.loads(proc.stdout.decode("utf-8-sig"))
    except (ValueError, OSError, subprocess.SubprocessError):
        raise Unavailable("Windows could not read the Start menu.") from None
    aliases = {"chrome": "google chrome", "edge": "microsoft edge", "firefox": "mozilla firefox"}
    matches = {r["AppID"] for r in rows if r["Name"].casefold() in {name, aliases.get(name, name)}}
    if len(matches) != 1 or not valid():
        raise Unavailable("No unique installed app. Use its Windows Start menu name.")
    return matches.pop()


def link(name):
    address = instant_link(name)
    if address:
        if (link_error(address) or urlsplit(address).scheme != "https" or not urlsplit(address).hostname
                or urlsplit(address).port not in (None, 443)):
            raise Unavailable("Use a standard HTTPS website.")
    return address


def open_target(view, name, valid, begin):
    address = link(name)
    name = name.casefold()
    if address:
        browser = _browser_exe(view.target.app) if view.target else None
        if not valid():
            raise Unavailable("Task interrupted.")
        begin()
        if browser:
            subprocess.Popen([browser, address], close_fds=True)
        else:
            os.startfile(address, "open")
        return "Requested browser navigation"
    name = {"google chrome": "chrome", "microsoft edge": "edge", "mozilla firefox": "firefox"}.get(name, name)
    if not re.fullmatch(r"[\w .()+&'-]{1,70}", name) or BLOCKED.search(name):
        raise Unavailable("Choose an ordinary desktop application.")
    rows = desktop_windows.resolve(Scope(name), view.target, view.windows, [])
    matching_apps = [r for r in rows if desktop_windows._key(r.target.app) == desktop_windows._key(name)]
    if matching_apps:
        rows = matching_apps
    if len(rows) == 1:
        return desktop_windows.operate(rows[0], WindowCommand("focus", Scope()), valid, begin,
                                       command_desktop.foreground)
    if rows:
        raise Unavailable("Several windows match. Use the window title.")
    exe = _browser_exe(name)
    app_id = None if exe else _installed(name, valid)
    if not valid():
        raise Unavailable("Task interrupted.")
    begin()
    if exe:
        subprocess.Popen([exe], close_fds=True)
    else:
        subprocess.Popen([str(Path(os.environ["SystemRoot"]) / "explorer.exe"),
                          "shell:AppsFolder\\" + app_id], close_fds=True)
    return "Requested app launch"


def focused(target):
    win.protect(target)
    try:
        proc = subprocess.run([str(win.reader()), str(target.hwnd), str(target.pid), "focus"],
                              check=True, timeout=4, stdin=subprocess.DEVNULL, capture_output=True,
                              creationflags=subprocess.CREATE_NO_WINDOW, cwd=win.reader().parent)
        data = json.loads(proc.stdout.decode("utf-8-sig"))
        return data["id"], data["role"]
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        raise Unavailable("Cannot verify the focused field.") from None


def fill(hit, text, valid, arrived):
    from utils.windows_input import send_unicode_input
    if hit.role not in ("edit", "combobox", "document") or not text.isprintable() or len(text) > 500:
        raise Unavailable("Choose an editable field and one line of text.")
    win.dispatch(hit, valid, arrived)
    time.sleep(.1)
    if not valid() or focused(hit.window) != (hit.identity, hit.role):
        raise Unavailable("The intended field did not take focus. Nothing typed.")
    active = command_desktop.foreground()
    if not same(active, hit.window) or not valid():
        raise Unavailable("Input focus changed.")
    if not send_unicode_input(text, preserve_formatting=True, cancel_check=lambda: not valid(),
                              target_hwnd=active.focus):
        raise Unavailable("Windows did not accept the text.")
    return "Text sent to selected field"


def drag(view, args, valid):
    start = view.pixel(args["x1"], args["y1"])
    end = view.pixel(args["x2"], args["y2"])
    if not (win.visible(view.target, start) and win.visible(view.target, end)):
        raise Unavailable("Drag area is covered.")
    view.check_pixels((args["x1"], args["y1"]), (args["x2"], args["y2"]))
    win.glide(start, valid)
    if not valid() or not win._near(win.cursor(), start, 1) or not win._free():
        raise Unavailable("Drag interrupted.")
    if win._input((2, 0, 0)) != 1:
        raise Unavailable("Windows declined the drag.")
    try:
        from utils.freefall.mapping import normalize_absolute
        screen = win.virtual_screen()
        for i in range(1, 21):
            if not valid():
                raise Unavailable("Drag stopped.")
            pos = tuple(round(a+(b-a)*i/20) for a,b in zip(start, end))
            if not win.visible(view.target, pos) or win._input((0xC001, *normalize_absolute(*pos, *screen))) != 1:
                raise Unavailable("Drag interrupted.")
            time.sleep(.016)
    finally:
        if win._input((4, 0, 0)) != 1:
            raise Unavailable("Check the mouse button after the drag.")
    return "Drag sent"
