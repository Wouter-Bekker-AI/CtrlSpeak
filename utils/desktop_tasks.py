"""A Freefall-style observe, act, settle and replan loop for the Windows assistant."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import os
import re
import threading
import time
from urllib.parse import urlsplit

from utils import agent_log, agent_routing, task_permissions as permissions
from utils.route_health import ProviderError
from utils.task_trace import RunTrace
from utils import task_evidence
from utils.guide_session import MAX_GUIDE_STEPS, resolve_hint
from utils import annotations as ann, command_desktop, desktop_windows, screen_vision, screen_windows as win, task_batch, task_desktop as desk, task_model
from utils.command_intents import Intent, Unavailable, normalized
from utils.freefall.commands import Command, NORM1000, PIXELS, _unquote, model_space, parse_all
from utils.freefall.draw import DrawBudget, asks_for_secret
from utils.screen_privacy import scrub
from utils.screen_targets import Hit, Query
from utils.window_intents import window_command

LIMIT = 30
MAX_NOTES = 12
MAX_NOTE_CHARS = 400
RISK = re.compile(r"\b(send|post|share|commit|submit|upload|download|remove|delete|erase|pay|buy|"
                  r"publish|order|book|email|approve|cancel|log ?in|sign ?in|sign ?out|install|"
                  r"allow|accept|save|close|discard|run|apply|reset|transfer|subscribe)\b", re.I)
SEARCH = re.compile(r"\b(search|find|look up|filter|lookup)\b", re.I)
CLIPBOARD_KEYS = frozenset({("control", "c"), ("control", "x")})
RECOVERABLE_ERRORS = (
    "covered", "outside", "changed", "focus", "unique", "missing", "ambiguous",
    "unsupported shortcut", "editable field", "declined", "matching",
    "window command", "usable action", "https", "scroll", "zoom", "corroborate",
    "administrator", "elevated", "uipi", "batch", "bundled", "alone", "coordinates",
)
_UIPI_TOKENS = ("administrator", "elevated", "uipi")
_SMART_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
_WINDOW_LINE = re.compile(r'^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?window\s+"([^"\r\n]{1,200})"`?\s*$', re.I)
_MONITOR_INSPECT = re.compile(
    r'^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?inspect\s+"?(?:monitor|display|screen)\s*(\d{1,2})"?`?\s*$',
    re.I,
)
_REPLY_LINE = re.compile(r'^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?reply\s*:?\s*(".*")`?\s*$', re.I)
_FAST_LOCAL_APPS = frozenset({"notepad", "calculator", "file explorer", "settings", "paint"})
_DROPDOWN_NAV_KEYS = frozenset({
    ("down",), ("up",), ("return",), ("escape",),
    ("home",), ("end",), ("pageup",), ("pagedown",), ("tab",),
    ("space",), ("left",), ("right",),
})
_SHELL_ITEM_ROLES = frozenset({"listitem", "treeitem", "dataitem"})
_SHELL_ITEM_KEYS = frozenset({
    ("f2",), ("return",), ("escape",), ("space",),
    ("down",), ("up",), ("left",), ("right",),
    ("home",), ("end",), ("pageup",), ("pagedown",),
    ("delete",), ("forwarddelete",),
})
_SHELL_EXPLORER_APPS = frozenset({"explorer", "file explorer"})
_POPUP_ROLES = frozenset({"listitem", "menuitem", "list", "menu", "combobox", "treeitem", "option"})
_POPUP_WINDOW_CLASSES = frozenset({"#32768", "chrome_widgetwin_2", "mozilladropdownwindowclass"})
_DESKTOP_WALLPAPER_APPS = frozenset({"explorer", "progman", "workerw", "shellexperiencehost", "desktop"})
_PUBLIC_SITE_TLDS = frozenset({
    "com", "org", "net", "io", "ai", "dev", "edu", "gov", "app", "co",
    "tv", "gg", "me", "info", "news", "wiki",
    "co.uk", "co.za", "org.uk", "com.au", "de", "fr", "nl", "jp", "ca",
})
_HARMLESS_SUBDOMAINS = frozenset({"www", "en", "m"})
_VISUAL_MEDIA_CLAIM = re.compile(
    r"\b(?:image|photo|picture|enlarged|full[- ]?size|lightbox|viewer|zoomed|expanded|opened|"
    r"preview|gallery|artwork|illustration|screenshot|video|player)\b",
    re.I,
)


def _is_same_app_modal_dialog(live, expected) -> bool:
    """True ONLY when a same-PID native Windows #32770 Save As / Open dialog took focus."""
    if not live or not expected or live.pid != expected.pid or live.hwnd == expected.hwnd:
        return False
    if desk.BLOCKED.search(getattr(live, "app", "") or ""):
        return False
    try:
        from utils.windows_input import get_class_name
        return get_class_name(live.hwnd) == "#32770"
    except Exception:
        return False
_ORIG_NEXT_TURN = task_model.next_turn
_ORIG_NEXT_TURN_FOR_ROUTE = task_model.next_turn_for_route

_FAILOVER_REASON_LABELS = {
    "rate_limited": "Rate limited",
    "credit_exhausted": "Credits exhausted",
    "quota_exhausted": "Quota exhausted",
    "budget_reached": "Spend limit reached",
    "auth_failed": "Auth error",
    "unavailable": "Unavailable",
}


class _BatchStepAbort(Unavailable):
    """Stop remaining steps in a multi-action batch without retrying."""


def _is_uipi_error(text: str) -> bool:
    low = str(text or "").casefold()
    return any(tok in low for tok in _UIPI_TOKENS)


def _format_uipi_notice(message: str) -> str:
    clean = " ".join(str(message or "").split())
    if "administrator" in clean.casefold() or "uipi" in clean.casefold():
        return clean[:220]
    return f"{clean} Windows blocks automated input to Administrator windows (UIPI).".strip()[:220]


def _matches_opened_app(requested_name: str, active_app: str) -> bool:
    req = str(requested_name or "").strip().casefold()
    app = str(active_app or "").strip()
    if not req or not app:
        return False
    req = {"google chrome": "chrome", "microsoft edge": "edge", "mozilla firefox": "firefox"}.get(req, req)
    app_key = desktop_windows._key(app)
    expected = desk._KNOWN_APP_KEYS.get(req)
    if expected is not None:
        return app_key in expected
    req_key = desktop_windows._key(req)
    return bool(req_key) and app_key == req_key


def _risk_at(view, point):
    """Keep the native control's review requirement for visual clicks too."""
    x, y = point
    for hit in view.hits.values():
        if hit.role in ("tabitem", "document", "window", "pane"):
            continue
        left, top, width, height = hit.rect
        if (left <= x < left + width and top <= y < top + height
                and permissions.sensitive_control(hit)):
            return hit
    return None


def _display_at(view, point):
    """Map a physical pointer to the observed layout without a second capture or a nearest-display guess."""
    if point is None:
        return ""
    x, y = point
    for monitor in view.prompt.get("monitors") or ():
        rect, number = monitor.get("rect"), monitor.get("number")
        if not rect or len(rect) != 4 or type(number) is not int or number < 1:
            continue
        if rect[0] <= x < rect[2] and rect[1] <= y < rect[3]:
            return f"Display {number}"
    return ""


def _activity_label(cmd, view, point=None):
    # Do not put arbitrary accessibility labels, typed text or titles on the bar.
    if cmd.verb == "press":
        label = "Pressing Enter" if cmd.args.get("keys") == ["return"] else "Sending a shortcut"
    elif cmd.verb == "open":
        label = "Opening the destination"
    else:
        label = task_batch.action_label(cmd)
    display = _display_at(view, point)
    return f"{label} · {display}" if display else label


def _probe_control(view, point, owner):
    """A different monitor or a newly revealed control can be missing from the original UIA list."""
    if not owner or getattr(view, "window_bounds", None) is None:
        return None, None
    target = command_desktop.Target(owner[0], owner[1], 0, owner[2])
    rows = win.probe_point(target, point) or ()
    risk = field = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not row.get("role") or not row.get("id"):
            continue
        hit = Hit(target, str(row["role"]), str(row.get("name") or ""), tuple(row.get("rect") or ()),
                  str(row["id"]), automation=str(row.get("automation") or ""), help=str(row.get("help") or ""),
                  parent=" / ".join(str(r.get("name") or "") for r in rows[index+1:index+4] if isinstance(r, dict)))
        if risk is None and permissions.sensitive_control(hit):
            risk = hit
        if field is None and hit.role in ("edit", "combobox") and len(hit.rect) == 4:
            field = desk.InputField.selected(hit)
    return risk, field


def _live_risk_at(view, point, owner):
    return _probe_control(view, point, owner)[0]


def requested(text):
    words = normalized(text)
    return (words.startswith(("task ", "task,", "do this ", "open ", "launch ", "search ", "navigate ",
                              "start ", "go online ", "look up ", "type ", "enter ", "fill "))
            or bool(re.search(r"\b(?:go to|visit|load) (?:https?://|www\.|(?:[\w-]+\.)+[a-z]{2,}\b)", words))
            or bool(re.search(r"\b(?:and then|then|and (?:search|find|open|click|go|select|type|navigate))\b", words)))


def parse_action(answer, view, *, allow_focused_type: bool = False):
    image_size = view.prompt.get("image_size") or (None, None)
    line = answer["action"]
    permissions.reject_sensitive_lines((line,))
    if not line.isprintable() or len(line) > 2200:
        raise Unavailable("Expected one action. Task stopped.")
    cleaned = line.translate(_SMART_QUOTES).strip()
    win_match = _WINDOW_LINE.fullmatch(cleaned)
    if win_match:
        spec = win_match.group(1).strip()
        task = window_command(spec)
        if not task:
            raise Unavailable('Invalid window command. Use e.g. window "Move Notepad to screen 2".')
        return Command("window", {"text": spec, "task": task}, f'window "{spec}"')
    mon_match = _MONITOR_INSPECT.fullmatch(cleaned)
    if mon_match:
        if not image_size[0]:
            raise Unavailable("A visual point needs a current image.")
        number = int(mon_match.group(1))
        return Command("inspect", {"monitor": number}, f'inspect "monitor {number}"')
    reply_match = _REPLY_LINE.fullmatch(cleaned)
    if reply_match:
        text = _unquote(reply_match.group(1)).strip()
        if not text or len(text) > 1200:
            raise Unavailable("Reply text is missing or too long (max 1200 characters).")
        cmd = Command("reply", {"text": text}, cleaned)
        permissions.reject_sensitive_text(cmd)
        return cmd
    space = NORM1000 if image_size[0] else PIXELS
    parsed = parse_all(line, elements=view.table, width=image_size[0], height=image_size[1], space=space)
    cmd = parsed[0] if len(parsed) == 1 else None
    allowed = {
        "open", "el_press", "el_focus", "el_type", "press", "move", "click", "double", "point",
        "scroll", "wait", "drag", "say", "done", "inspect", "type", "note",
    } | ann.FREEFALL_DRAW_VERBS
    if not isinstance(cmd, Command) or cmd.verb not in allowed:
        raise Unavailable("No usable action on this screen. Task stopped.")
    permissions.reject_sensitive_text(cmd)
    if cmd.verb == "note":
        note_text = str(cmd.args.get("text") or "").strip()
        if not note_text or len(note_text) > MAX_NOTE_CHARS:
            raise Unavailable("Note text is missing or too long (max 400 characters).")
        cmd.args["text"] = note_text
    if cmd.verb in ("move", "click", "double", "drag", "inspect",
                    "box", "highlight", "circle", "ellipse", "arrow", "label", "card", "text", "step") and not image_size[0]:
        raise Unavailable("A visual point needs a current image.")
    return cmd


def contains_words(goal, value):
    words = set(re.findall(r"\w+", goal.casefold()))
    requested_words = set(re.findall(r"\w+", value.casefold()))
    return bool(requested_words) and requested_words <= words


def _spoken_public_domain_matches_goal(hostname: str, goal: str) -> bool:
    """True when a clean public hostname's brand label (len >= 3) is spoken in goal."""
    host = str(hostname or "").casefold().rstrip(".")
    if not host or ":" in host or re.fullmatch(r"[\d.]+", host):
        return False
    domain = host.removeprefix("www.")
    goal_low = str(goal or "").casefold()
    if re.search(r"(?<![\w.-])(?:www\.)?" + re.escape(domain) + r"(?![\w.-])", goal_low):
        return True
    labels = host.split(".")
    if len(labels) >= 3 and labels[0] in _HARMLESS_SUBDOMAINS:
        labels = labels[1:]
    brand = ""
    if len(labels) == 3 and f"{labels[1]}.{labels[2]}" in _PUBLIC_SITE_TLDS:
        brand = labels[0]
    elif len(labels) == 2 and labels[1] in _PUBLIC_SITE_TLDS:
        brand = labels[0]
    if len(brand) < 3 or not re.fullmatch(r"[a-z0-9-]+", brand):
        return False
    spoken = r"\s*".join(re.escape(ch) for ch in brand)
    return bool(re.search(r"(?<![\w.-])" + spoken + r"(?![\w.-])", goal_low))


def review_needed(cmd, goal, hit, previous, *, autonomous=False):
    if cmd.verb == "move":
        return False
    if permissions.sensitive_control(hit) or permissions.shortcut_review(cmd, goal):
        return True
    if cmd.verb in ("type", "el_type"):
        # Pasting a URL into an address bar is also a navigation path.
        text = cmd.args["text"].strip()
        if re.fullmatch(r"(?:[a-z][a-z0-9+.-]*://|www\.)\S+", text, re.I):
            return review_needed(Command("open", {"text": text}, "open"), goal, None, previous)
    if autonomous:
        if cmd.verb == "open":
            name = cmd.args["text"]
            if permissions.environment_review(cmd, None):
                return True
            if desk.link(name):
                return review_needed(cmd, goal, None, previous)
        if cmd.verb in ("type", "el_type"):
            # Credential-like instructions are sensitive even as plain text.
            return bool(re.search(r"\b(password|passcode|2fa|otp|secret key|api key|credential)\b",
                                  cmd.args.get("text", ""), re.I))
        if hit and hit.role == "region" and permissions.consequential(goal) and not SEARCH.search(goal):
            return True
        return False
    if hit and (hit.needs_review or RISK.search(hit.name) or hit.anonymous):
        return True
    if cmd.verb == "open":
        name = cmd.args["text"]
        address = desk.link(name)
        if address:
            url = urlsplit(address)
            if url.username or url.password or not url.hostname:
                return True
            literal = re.escape(address.casefold())
            if re.search(r"(?<![\w./])" + literal + r"(?=$|[\s,!?])", goal.casefold()):
                return False
            if url.query or url.fragment or url.path not in ("", "/") or url.port:
                return True
            if permissions.consequential(goal) and not SEARCH.search(goal):
                return True
            return not _spoken_public_domain_matches_goal(url.hostname, goal)
        return not contains_words(goal, name)
    if cmd.verb in ("el_type", "type"):
        return not contains_words(goal, cmd.args["text"]) or bool(RISK.search(goal))
    if cmd.verb == "press" and cmd.args["keys"] == ["return"]:
        is_calc = bool(re.search(r"\b(?:calc(?:ulate|ulator)?|compute|equals?)\b", goal, re.I)) and not RISK.search(goal)
        return not (previous and (SEARCH.search(goal) or is_calc))
    return cmd.verb in ("click", "double", "drag", "point", "window")


class Runner:
    """One task owns the same command ticket from microphone to final observation."""
    def __init__(self, commands, job, goal):
        self.c, self.job, self.goal = commands, job, goal
        # Lock the pointer pacing and overview size for this request.
        self.pace = desk.task_pace(commands)
        self.pace_name = {1600: "quick", 2048: "balanced", 2560: "precise"}.get(
            getattr(self.pace, "overview_edge", 2048), "balanced"
        )
        self.guide = getattr(job, "guide", None)
        self.ask_only = getattr(job, "ask_only", False)
        self.approved = threading.Event()
        self.history = []
        self.notes = []
        self.recent = Counter()
        self.attempts = Counter()
        self.recent_points = []
        self.spatial_clicks = Counter()
        self.verified_outcomes = []
        self.draw_budget = DrawBudget()
        self.drew_annotations = False
        self.last_field = None
        self.activity = ""
        self.last_changed = False
        self.any_changed = False
        self.last_visual_delta = 0.0
        self.max_visual_delta = 0.0
        self.last_structural_change = False
        self._contact = None
        self.last_owner = None
        self.mutations = 0
        self.seq = 0
        self.refreshes = 0
        self.recoveries = 0
        self.batch_recoveries = 0
        self.ocr = False
        self.zoom_box = None
        self._failover_count = 0
        self._last_observe_ms = 0
        self._last_plan_ms = 0
        self._last_review_ms = 0
        self._last_review_triggered = False
        self._last_review_reason = ""
        raw_mode = getattr(commands, "approval_mode", None)
        if not raw_mode:
            raw_mode = (getattr(getattr(commands, "host", None), "settings", None) or {}).get(
                "assistant_approval_mode", "dangerous"
            )
        mode_norm = str(raw_mode or "dangerous").strip().lower()
        self.approval_mode = mode_norm if mode_norm in ("none", "dangerous", "always") else "dangerous"
        # The observation scope and destination stay paired per turn; ranked failover
        # may only occur inside _plan_with_failover BEFORE any input is dispatched.
        self.vision_preferred = False
        vision_notice = ""
        if hasattr(commands, "effective_agent_route_for_goal"):
            initial_route, vision_notice, self.vision_preferred = commands.effective_agent_route_for_goal(goal)
            if not initial_route:
                raise Unavailable("No eligible task route. Check the key, plan and limits under AI Providers.")
        else:
            initial_route = (
                commands.effective_agent_route() if hasattr(commands, "effective_agent_route") else ""
            ) or task_model._resolve_provider(commands)
        if hasattr(commands, "set_vision_notice"):
            commands.set_vision_notice(vision_notice)
        self.route_id = ""
        self.provider = ""
        self.model = ""
        self.route = ""
        self.share_image = False
        self.full_desktop = False
        self.autonomous = False
        self.glide_seconds = self.pace.local_glide_seconds
        self._failed_over = False
        self._initial_task_provider = getattr(commands, "task_provider", "")
        self._initial_routing = (
            dict(commands.agent_routing) if isinstance(getattr(commands, "agent_routing", None), dict) else None
        )
        self._apply_route(initial_route)
        trace_engine = self.route_id if self.route_id in agent_routing.ROUTE_IDS else self.provider
        self.trace = RunTrace(
            trace_engine,
            "ask" if self.ask_only else "guide" if self.guide else "run",
            spoken=getattr(job, "voice", False),
            model=self.model,
            vision_preferred=self.vision_preferred,
        )
        self.run_log = agent_log.RunLogBuilder(
            prompt=goal,
            input_mode="voice" if getattr(job, "voice", False) else "text",
            approval_mode=self.approval_mode,
            route_id=self.route_id or self.provider,
            model=self.model,
            queued_count=len(getattr(commands, "_queued_prompts", ())),
        )

    def _emit_pointer(self, point, kind: str = "click") -> None:
        emitter = getattr(self.c, "emit_pointer_event", None)
        if callable(emitter) and point is not None:
            try:
                emitter(point, kind)
            except Exception:
                pass

    def _apply_route(self, route_id: str) -> None:
        commands = self.c
        rid = route_id if route_id in agent_routing.ROUTE_META else ""
        if rid:
            self.route_id = rid
            self.provider = agent_routing.legacy_provider_for_route(rid)
            self.model = (
                commands.route_model(rid) if hasattr(commands, "route_model")
                else agent_routing.default_model_for(rid)
            )
            if rid == "openai_sub":
                self.route = f"Codex ({self.model})"
                self.share_image = True
                self.full_desktop = True
                self.autonomous = True
            elif rid == "openai_paid":
                self.route = f"OpenAI ({self.model})"
                self.share_image = True
                self.full_desktop = True
                self.autonomous = True
            elif rid == "antigravity_sub":
                self.route = "Helium" if self.model == "gemini-helium-high" else f"Antigravity ({self.model})"
                self.share_image = False
                self.full_desktop = False
                self.autonomous = False
            elif rid in agent_routing.GEMINI_ROUTES:
                self.route = f"{agent_routing.route_label(rid, short=True)} ({self.model})"
                self.share_image = commands.assistant.vision
                self.full_desktop = getattr(commands.assistant, "gemini_scope", "text") == "desktop"
                self.autonomous = self.full_desktop or rid == "gemini_paid" or (
                    hasattr(commands, "_has_agent_key") and commands._has_agent_key(rid)
                )
        else:
            # Legacy provider fallback (e.g. lightweight mocked commands in unit tests).
            self.route_id = ""
            self.provider = route_id
            if route_id == "openai":
                self.model = getattr(commands, "task_model", "gpt-6.1-terra") or "gpt-6.1-terra"
                self.route = f"OpenAI ({self.model})"
                self.share_image = True
                self.full_desktop = True
                self.autonomous = True
            elif route_id == "helium":
                self.model = "gemini-helium-high"
                self.route = "Helium"
                self.share_image = False
                self.full_desktop = False
                self.autonomous = False
            else:
                self.model = "gemini-3.5-flash-lite"
                self.route = "Gemini"
                self.share_image = bool(commands.assistant.vision)
                self.full_desktop = False
                self.autonomous = False
        self.glide_seconds = self.pace.glide_seconds if self.autonomous else self.pace.local_glide_seconds
        if self.guide is not None:
            self.guide.provider = self.provider

    def valid(self):
        if self.ask_only:
            if not self.c.ask_only:
                return False
            if self._failed_over:
                if (getattr(self.c, "task_provider", "") != self._initial_task_provider
                        or getattr(self.c, "agent_routing", None) != self._initial_routing):
                    return False
            elif self.c.effective_task_provider() != self.provider:
                return False
        if self.guide:
            if self.c.guide is not self.guide:
                return False
            if self._failed_over:
                if (getattr(self.c, "task_provider", "") != self._initial_task_provider
                        or getattr(self.c, "agent_routing", None) != self._initial_routing):
                    return False
            elif self.c.effective_task_provider() != self.guide.provider:
                return False
        return (self.c.assistant.tasks and self.c.assistant.enabled and self.c.actions
                and self.c._current(self.job))

    def stage(self, phase, message, *, rect=None, activity=""):
        with self.c.lock:
            if not self.valid():
                raise Unavailable("Task interrupted.")
            self.activity = activity
            self.c.phase = phase
            self.c.title = ("Ask only" if self.ask_only else "Guide · No input" if self.guide
                            else f"Task · Step {min(len(self.history)+1, LIMIT)} of {LIMIT}")
            self.c.message = message
            self.c.rect = rect

    def _plan(self, current, history, **options):
        answer, _view = self._plan_with_failover(current, history, **options)
        return answer

    def _plan_with_failover(self, current, history, **options):
        """Plan one turn with ranked automatic failover STRICTLY before any input dispatch."""
        view = current
        tried: list[str] = []
        health = getattr(self.c, "route_health", None)
        use_legacy_hook = (task_model.next_turn is not _ORIG_NEXT_TURN) or (not self.route_id)

        while True:
            if not self.valid():
                raise Unavailable("Task interrupted.")
            rid = self.route_id or self.provider
            model = self.model
            tried.append(rid)
            route_cfg = (
                (getattr(self.c, "agent_routing", None) or {}).get("routes", {}).get(rid)
                or (agent_routing.default_route_config(rid) if rid in agent_routing.ROUTE_META else {})
            )
            try:
                if health is not None and rid in agent_routing.PAID_ROUTE_IDS:
                    health.preflight_budget(rid, route_cfg)
                plan_t0 = time.monotonic()
                with self.trace.track("plan"):
                    if use_legacy_hook:
                        answer = task_model.next_turn(self.c, self.goal, history, view, self.valid, **options)
                        usage = {"input_tokens": 0, "output_tokens": 0}
                    elif task_model.next_turn_for_route is _ORIG_NEXT_TURN_FOR_ROUTE:
                        answer, usage = task_model.next_turn_for_route(
                            self.c, rid, model, self.goal, history, view, self.valid, pace=self.pace_name, **options
                        )
                    else:
                        answer, usage = task_model.next_turn_for_route(
                            self.c, rid, model, self.goal, history, view, self.valid, **options
                        )
                plan_ms = max(1, int(round((time.monotonic() - plan_t0) * 1000.0)))
                self._last_plan_ms = plan_ms
                if (health is not None and rid in agent_routing.ROUTE_META
                        and self.valid() and not self.job.cancelled.is_set()):
                    try:
                        health.record_success(rid, latency_ms=plan_ms)
                    except TypeError:
                        health.record_success(rid)
                    in_tok = int(usage.get("input_tokens") or 0)
                    out_tok = int(usage.get("output_tokens") or 0)
                    if in_tok or out_tok:
                        if not usage.get("metered"):
                            health.ledger.record_usage(rid, model, in_tok, out_tok, route_cfg)
                        if agent_routing.is_paid_route(rid):
                            from utils.route_health import estimate_cost_usd
                            self.trace.add_cost(estimate_cost_usd(model, in_tok, out_tok))
                return answer, view
            except ProviderError as err:
                if not self.valid() or self.job.cancelled.is_set():
                    raise Unavailable("Task interrupted.") from None
                cooldown_s = 0
                if health is not None and rid in agent_routing.ROUTE_META:
                    cooldown_s = health.record_error(rid, err)
                if not err.failover_allowed or not hasattr(self.c, "next_failover_route"):
                    raise
                next_rid = self.c.next_failover_route(rid, tried=tried)
                if not next_rid or next_rid in tried:
                    raise
                old_modality = (self.full_desktop, self.share_image)
                old_label = agent_routing.route_label(rid, short=True)
                reason_text = _FAILOVER_REASON_LABELS.get(err.kind, "Unavailable")
                if err.kind == "rate_limited" and cooldown_s > 0:
                    reason_text = f"{reason_text} · {cooldown_s}s"
                self._failed_over = True
                self._failover_count = getattr(self, "_failover_count", 0) + 1
                self._apply_route(next_rid)
                if next_rid in agent_routing.GEMINI_ROUTES and not self.share_image:
                    self.c.set_vision_notice("Gemini uses text and local OCR only. Change screen sharing in Controls for images.")
                new_label = agent_routing.route_label(next_rid, short=True)
                notice = f"Switched from {old_label} ({reason_text}) → {new_label}"
                if hasattr(self.c, "set_fallback_notice"):
                    self.c.set_fallback_notice(notice, err.kind)
                self.trace.failover(next_rid, err.kind, new_model=self.model)
                if (self.full_desktop, self.share_image) != old_modality:
                    # Cross-modality failover (vision <-> controls-only): re-observe in matching scope
                    # before calling fallback planner so coordinates/controls match 100%.
                    view = self.observe()
                use_legacy_hook = task_model.next_turn is not _ORIG_NEXT_TURN

    def observe(self):
        t0 = time.monotonic()
        with self.trace.track("observe"):
            view = self._observation()
        self._last_observe_ms = max(0, int(round((time.monotonic() - t0) * 1000.0)))
        return view

    def _observation(self):
        if self.activity == "check":
            self.stage("checking", "Checking the result", activity="check")
        else:
            self.stage("checking", "Reading your screens" if self.full_desktop else "Reading this window",
                       activity="look")
        self.seq += 1
        zoom = self.zoom_box
        self.zoom_box = None
        if self.full_desktop:
            options = {"overview_edge": self.pace.overview_edge} if self.pace.overview_edge != 2048 else {}
            if self.seq == 1 and zoom is None and not self.guide and not self.ask_only:
                view = desk.observe(self.seq, self.job.target, self.goal, self.share_image, self.valid,
                                    ocr=self.ocr, full_desktop=True, zoom_box=zoom, use_prefetch=True, **options)
            else:
                view = desk.observe(self.seq, self.job.target, self.goal, self.share_image, self.valid,
                                    ocr=self.ocr, full_desktop=True, zoom_box=zoom, **options)
        else:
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
            self.activity = ""
            c.title, c.phase = "Review task step", "review"
            c.message = description
        while not self.approved.wait(.05):
            if not self.valid():
                raise Unavailable("Review expired or cancelled.")
        self.stage("checking", "Checking the approved target", activity="check")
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

    def settle(self, cmd, before, *, extra_wait: float = 0.0):
        self.stage("checking", "Waiting for the window" if cmd.verb == "open" else "Checking the result",
                   activity="check")
        # Allow the action itself to change focus. Adopt only the new foreground,
        # and never keep the exception active during a model call.
        app_low = (before.target.app.casefold() if before.target and getattr(before.target, "app", None) else "")
        is_browser = bool(before.target and before.target.app in win.BROWSER_APPS.values())
        if cmd.verb == "move":
            initial_wait = .24
        elif cmd.verb in ("click", "el_press") and cmd.args.get("button") == "right":
            initial_wait = .18
        elif self.autonomous and cmd.verb == "window":
            initial_wait = .06
        elif self.autonomous and is_browser and cmd.verb in ("click", "double", "press"):
            initial_wait = .26
        elif self.autonomous and app_low in _FAST_LOCAL_APPS and cmd.verb != "open":
            initial_wait = .07
        elif self.autonomous and cmd.verb in ("type", "el_type"):
            initial_wait = .12
        else:
            initial_wait = .16
        if extra_wait > 0.0 and is_browser:
            initial_wait = max(initial_wait, min(1.5, float(extra_wait)))
        until = time.monotonic() + (3.5 if cmd.verb == "open" else .65)
        opened_new = False
        while True:
            if self.job.cancelled.wait(initial_wait) or not self.valid():
                raise Unavailable("Task stopped.")
            initial_wait = .12
            current = self.c.desktop.foreground()
            if (not self.autonomous and (current is None or (getattr(current, "app", "") or "").casefold() == "explorer")
                    and time.monotonic() < until):
                # Brief 120ms focus settle retry on non-autonomous routes when taskbar/popup flickers.
                for _ in range(4):
                    if self.job.cancelled.wait(.03) or not self.valid():
                        raise Unavailable("Task stopped.")
                    retry_fg = self.c.desktop.foreground()
                    if retry_fg is not None and (getattr(retry_fg, "app", "") or "").casefold() != "explorer":
                        current = retry_fg
                        break
            if current and (cmd.verb != "open" or not desk.same(current, before.target)):
                opened_new = cmd.verb == "open" and not desk.same(current, before.target)
                break
            if time.monotonic() >= until:
                break
            if cmd.verb == "open" and current and desk.link(cmd.args["text"]) and time.monotonic() > until-2.7:
                break
        if opened_new:
            # Give newly launched/switched windows (especially UWP XAML apps) time to finish first-paint.
            app_name = (getattr(current, "app", "") or "").casefold()
            if app_name in ("calculator", "settings"):
                paint_wait = .42
            elif app_name in _FAST_LOCAL_APPS:
                paint_wait = .18
            else:
                paint_wait = .28
            if self.job.cancelled.wait(paint_wait) or not self.valid():
                raise Unavailable("Task stopped.")
            current = self.c.desktop.foreground() or current
        if not current and self.full_desktop:
            # Fullscreen transitions (e.g. browser HTML5 fullscreen) can briefly leave
            # GetForegroundWindow() empty while Windows recreates the presentation surface.
            retry_until = time.monotonic() + .35
            while not current and time.monotonic() < retry_until:
                if self.job.cancelled.wait(.05) or not self.valid():
                    raise Unavailable("Task stopped.")
                current = self.c.desktop.foreground()
            if not current:
                current = before.target
        with self.c.lock:
            self.job.delivered = None
            self.job.changing_window = False
            if not current:
                raise Unavailable("No active window after this step.")
            self.job.target = current
        return self.observe()

    def target(self, view, cmd, *, allow_lively=False, after_hover=False):
        if cmd.verb.startswith("el_"):
            return view.hits[cmd.args["el"]]
        if cmd.verb in ("click", "double", "drag"):
            if cmd.verb == "drag":
                view.check_pixels((cmd.args["x1"], cmd.args["y1"]), (cmd.args["x2"], cmd.args["y2"]))
                x, y = view.pixel(cmd.args["x1"], cmd.args["y1"])
            else:
                if after_hover and view.scope in ("desktop", "zoom"):
                    x, y = view.pixel(cmd.args["x"], cmd.args["y"])
                    if not view._same_window_and_bounds(x, y):
                        raise win.StaleTarget("The visual target changed.")
                else:
                    view.check_pixels((cmd.args["x"], cmd.args["y"]), allow_lively=allow_lively)
                    x, y = view.pixel(cmd.args["x"], cmd.args["y"])
            if view.scope == "window":
                if not win.visible(view.target, (x, y)):
                    raise Unavailable("The visual target is covered.")
            else:
                if not win.point_on_monitor(x, y):
                    raise Unavailable("Point is outside connected monitors.")
                owner = win.window_at((x, y))
                if owner and (desk.BLOCKED.search(owner[2]) or desk.BLOCKED.search(owner[3])):
                    raise Unavailable("Protected password manager window. Review required.")
                self._contact = owner
            patch = screen_vision._patch((x, y))
            source = "OpenAI" if self.provider == "openai" else "Gemini"
            risk = _risk_at(view, (x, y))
            label = (risk.name or risk.help or risk.automation) if risk else "Visual target"
            return Hit(view.target, "region", label, (x-10, y-10, 20, 20),
                       screen_vision.fingerprint(screen_vision.capture(patch)), source)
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

    def act(self, view, cmd, answer, *, after_hover=False):
        self._contact = None
        if cmd.verb == "wait":
            self.stage("checking", "Waiting for the app", activity="check")
            if self.job.cancelled.wait(min(cmd.args["ms"], 2500)/1000):
                raise Unavailable("Task stopped.")
            if not self.full_desktop:
                self.ocr = True
            return "Waited and checked again"
        if cmd.verb == "inspect":
            if "monitor" in cmd.args:
                num = cmd.args["monitor"]
                monitors = view.prompt.get("monitors") or win.display_rects()
                match = next((m for m in monitors if int(m.get("number", 0)) == num), None)
                if not match or len(match.get("rect") or ()) != 4:
                    raise Unavailable(f"Monitor {num} is missing. Choose an available monitor number or inspect X Y W H.")
                self.zoom_box = tuple(int(v) for v in match["rect"])
                return f"Zoomed into monitor {num}"
            self.zoom_box = view.desktop_rect(cmd.args["x"], cmd.args["y"], cmd.args["w"], cmd.args["h"])
            return "Zoomed into requested region"
        if getattr(self.c, "annotations", None):
            # A prior unpinned pointer cannot describe or verify the next desktop state.
            try:
                self.c.clear_annotations(keep_pinned=True)
            except TypeError:
                self.c.clear_annotations()
            self.drew_annotations = False
        allow_cross_window = view.scope in ("desktop", "zoom") and cmd.verb in ("move", "click", "double", "drag", "scroll", "window")
        if cmd.verb not in ("open", "window") and not allow_cross_window and (not view.target or desk.BLOCKED.search(view.target.app)):
            raise Unavailable("Choose an ordinary app for this task.")
        if cmd.verb == "move":
            pt = view.pixel(cmd.args["x"], cmd.args["y"])
            owner = win.window_at(pt)
            if owner and (desk.BLOCKED.search(owner[2]) or desk.BLOCKED.search(owner[3])):
                raise Unavailable("Protected password manager window. Cannot hover there.")
            self.stage("aiming", _activity_label(cmd, view, pt), activity="act")
            self._emit_pointer(pt, "move")
            with win.glide_speed(self.glide_seconds):
                return win.move_point(pt, self.valid)
        allow_lively = bool(
            self.autonomous
            and not answer["review"]
            and cmd.verb in ("click", "double")
            and view.scope in ("desktop", "zoom")
        )
        # Hovering over a native Win32/Chrome popup menu item repaints its highlight;
        # avoid false StaleTarget rejections on open menus.
        popup_target = False
        if cmd.verb in ("click", "double") and view.scope in ("desktop", "zoom"):
            try:
                from utils.windows_input import get_class_name
                pt_check = view.pixel(cmd.args["x"], cmd.args["y"])
                own_check = win.window_at(pt_check)
                if own_check and (
                    get_class_name(own_check[0]) in _POPUP_WINDOW_CLASSES
                    or bool(getattr(view.target, "menu_open", False))
                ):
                    popup_target = True
            except Exception:
                popup_target = False
        hit = self.target(view, cmd, allow_lively=allow_lively, after_hover=(after_hover or popup_target))
        contact = self._contact
        visual = hit is not None and hit.role == "region"
        sampled_risk, sampled_field = _probe_control(view, hit.center, contact) if visual else (None, None)
        risk = sampled_risk or (_risk_at(view, hit.center) if visual else None)
        if cmd.verb == "drag":
            drop = view.pixel(cmd.args["x2"], cmd.args["y2"])
            drop_owner = win.window_at(drop) if view.scope in ("desktop", "zoom") else None
            risk = risk or _risk_at(view, drop) or _live_risk_at(view, drop, drop_owner)
        keyboard = cmd.verb in ("type", "press")
        focus = desk.focused(view.target) if keyboard else None
        is_dropdown_nav = False
        is_shell_item_nav = False
        combo_keys = tuple(cmd.args.get("keys") or ()) if cmd.verb == "press" else ()
        if cmd.verb == "press" and combo_keys in _SHELL_ITEM_KEYS:
            target_app_low = str(getattr(view.target, "app", "") or "").casefold() if view.target else ""
            if (
                (focus is not None and focus[1] in _SHELL_ITEM_ROLES)
                or (self.last_field is not None and self.last_field.focus is not None
                    and self.last_field.focus[1] in _SHELL_ITEM_ROLES)
                or (target_app_low in _SHELL_EXPLORER_APPS
                    and (focus is None or focus[1] in (_SHELL_ITEM_ROLES | {"list", "tree", "pane", "window", "group", "table"})))
            ):
                is_shell_item_nav = True
        if keyboard and self.last_field and not self.last_field.accepts(view.target, focus):
            if (
                cmd.verb == "press"
                and combo_keys in _DROPDOWN_NAV_KEYS
                and (
                    self.last_field.focus[1] in ("combobox", "menuitem", "menu", "button")
                    or (focus is not None and focus[1] in _POPUP_ROLES)
                    or bool(getattr(view.target, "menu_open", False))
                )
            ):
                is_dropdown_nav = True
            elif is_shell_item_nav:
                self.last_field = None
            else:
                self.last_field = None
                raise Unavailable("The input field changed. No further keys sent.")
        elif (
            cmd.verb == "press"
            and combo_keys in _DROPDOWN_NAV_KEYS
            and (
                bool(getattr(view.target, "menu_open", False))
                or (focus is not None and focus[1] in _POPUP_ROLES)
            )
        ):
            is_dropdown_nav = True
        focused_hit = next((item for item in view.hits.values()
                            if focus and (item.identity, item.role) == focus), None)
        mode = getattr(self, "approval_mode", "dangerous")
        dynamic_review = permissions.environment_review(cmd, view.target, focus, focused_hit)
        self._last_review_triggered = False
        self._last_review_reason = ""
        self._last_review_ms = 0
        if mode == "none":
            need_review = False
        elif mode == "always":
            need_review = True
        else:
            need_review = bool(
                answer["review"]
                or dynamic_review
                or review_needed(cmd, self.goal, risk or hit, self.last_field, autonomous=self.autonomous)
            )
        if need_review:
            if answer.get("steps"):
                raise _BatchStepAbort("A newly focused control needs a separate, reviewed action.")
            display_hit = risk or hit or focused_hit
            display_target = (command_desktop.Target(contact[0], contact[1], 0, contact[2])
                              if contact else view.target)
            detail = permissions.review_text(cmd, display_hit, display_target)
            self._last_review_triggered = True
            self._last_review_reason = detail[:160]
            rev_t0 = time.monotonic()
            with self.trace.track("review"):
                self.review(detail, hit or focused_hit)
            self._last_review_ms = max(0, int(round((time.monotonic() - rev_t0) * 1000.0)))
            if keyboard and (not desk.same(self.c.desktop.foreground(), view.target)
                             or desk.focused(view.target) != focus):
                raise Unavailable("The approved input destination is no longer active.")
            if hit and hit.role == "region":
                # The user may have spent seconds reading the review. Bind
                # approval to the same control, pixels and native window.
                before_owner = self._contact
                fresh = self.target(view, cmd)
                if fresh.identity != hit.identity or self._contact != before_owner:
                    raise win.StaleTarget("The approved target changed.")
        live_fg_now = self.c.desktop.foreground()
        modal_ok = bool(
            getattr(self, "full_desktop", False)
            and cmd.verb in ("press", "type")
            and _is_same_app_modal_dialog(live_fg_now, view.target)
        )
        if modal_ok:
            view = replace(view, target=live_fg_now)
            with self.c.lock:
                self.job.target = live_fg_now
        if not self.valid() or (not allow_cross_window and not modal_ok and cmd.verb not in ("open", "window") and view.target and not desk.same(live_fg_now, view.target)):
            raise Unavailable("Window changed. Task stopped.")
        if hit:
            self.stage("aiming", _activity_label(cmd, view, hit.center),
                       activity="act", rect=list(hit.rect))
        else:
            point = focused_hit.center if focused_hit and keyboard else None
            self.stage("checking", _activity_label(cmd, view, point), activity="act")
        previous = self.last_field
        self.last_field = None
        if cmd.verb == "open":
            return desk.open_target(view, cmd.args["text"], self.valid, self.begin)
        if cmd.verb == "window":
            return desk.arrange_window(view, cmd.args["task"], self.valid, self.begin)
        if cmd.verb == "type":
            # A click can enter a password field within the same window.
            # Query UIA after the focus transition, before sending any text.
            bound_focus = focus if (focus and focus[0]) else None
            result = desk.type_focused(cmd.args["text"], self._keyboard_guard(view.target),
                                       self.arrived, expected=bound_focus)
            self.last_field = desk.InputField(view.target, bound_focus) if bound_focus is not None else None
            return result
        if not allow_cross_window:
            win.protect(view.target)
        if cmd.verb == "el_focus" and hit.role not in ("edit", "combobox", "document"):
            raise Unavailable("Choose an editable field to focus.")
        if cmd.verb == "el_type":
            self._emit_pointer(hit.center, "click")
            with win.glide_speed(self.glide_seconds):
                result = desk.fill(hit, cmd.args["text"], self.valid, self.arrived)
            self.last_field = desk.InputField.selected(hit)
            return result
        if cmd.verb == "press":
            combo = tuple(cmd.args["keys"])
            keys = desk.resolve_keys(combo)
            if not keys:
                raise Unavailable("Unsupported shortcut. Task stopped.")
            if (not self.autonomous or previous) and not is_dropdown_nav and not is_shell_item_nav:
                live_fg = self.c.desktop.foreground()
                if not previous and live_fg and not desk.same(live_fg, view.target):
                    raise Unavailable("The focused control changed.")
                was_focused = next(((h.identity, h.role) for h in view.hits.values() if h.focused), None)
                if (was_focused and focus and was_focused != focus
                        and focus[1] not in ({"edit", "combobox", "document"} | _POPUP_ROLES)):
                    raise Unavailable("The focused control changed.")
            clip_before = desk.clipboard_sequence() if combo in CLIPBOARD_KEYS else None
            self.begin()
            guard_field = None if (is_dropdown_nav or is_shell_item_nav) else focus
            command_desktop._send(keys, self._keyboard_guard(view.target, guard_field, allow_popup=is_dropdown_nav))
            if is_dropdown_nav and previous is not None and combo not in (("return",), ("escape",), ("tab",)):
                # Keep combobox/dropdown context active across consecutive arrow-key steps.
                self.last_field = previous
            if clip_before is not None:
                for _ in range(5):
                    time.sleep(.05)
                    clip_after = desk.clipboard_sequence()
                    if clip_after is not None and clip_after != clip_before:
                        return "Verified · Clipboard updated"
                return "Shortcut sent · Clipboard did not change (select text first)"
            return "Sent keyboard shortcut"
        if cmd.verb == "scroll":
            dx, dy = cmd.args["dx"], cmd.args["dy"]
            if (not dy and not dx) or (dx and dy):
                raise Unavailable("Choose a vertical or horizontal scroll.")
            point = None
            if cmd.args["x"] or cmd.args["y"]:
                point = view.pixel(cmd.args["x"], cmd.args["y"])
                self.stage("checking", _activity_label(cmd, view, point), activity="act")
            target_win = view.target
            if allow_cross_window and point is not None:
                owner = win.window_at(point)
                if not owner or str(owner[2] or "").casefold() in _DESKTOP_WALLPAPER_APPS:
                    surface = owner[2] if owner and owner[2] else "Desktop wallpaper"
                    return (
                        f"Scroll landed on {surface} outside the target window — page did not move; "
                        "scroll inside the target window bounds or press ctrl+f"
                    )
                self._contact = owner
                target_win = command_desktop.Target(owner[0], owner[1], 0, owner[2])
            max_ticks = 36 if self.autonomous else 8
            if dy:
                direction, ticks = ("scroll down" if dy < 0 else "scroll up"), min(abs(dy), max_ticks)
            else:
                direction, ticks = ("scroll right" if dx > 0 else "scroll left"), min(abs(dx), max_ticks)
            with win.glide_speed(self.glide_seconds):
                if self.autonomous:
                    return win.scroll(target_win, direction, self.valid, self.arrived, point=point, ticks=ticks, verify=False)
                return win.scroll(target_win, direction, self.valid, self.arrived, point=point, ticks=ticks)
        if cmd.verb == "drag":
            if view.scope == "window" and not win.unchanged(hit):
                raise win.StaleTarget("The drag target moved.")
            self._emit_pointer(view.pixel(cmd.args["x1"], cmd.args["y1"]), "drag")
            with win.glide_speed(self.glide_seconds):
                res_drag = desk.drag(view, cmd.args, self.valid, self.arrived)
            self._emit_pointer(view.pixel(cmd.args["x2"], cmd.args["y2"]), "drag")
            return res_drag
        gesture = "click"
        if cmd.verb == "double" or cmd.args.get("count") == 2:
            gesture = "double click"
        elif cmd.args.get("button") == "right":
            gesture = "right click"
        elif cmd.args.get("button", "left") != "left" or cmd.args.get("count", 1) > 2:
            raise Unavailable("Unsupported pointer gesture.")
        p_kind = "double" if gesture == "double click" else "rightclick" if gesture == "right click" else "click"
        self._emit_pointer(hit.center, p_kind)
        with win.glide_speed(self.glide_seconds):
            if allow_cross_window and cmd.verb in ("click", "double"):
                def arrived(dest):
                    owner = win.window_at(dest)
                    same_owner = bool(owner and self._contact and owner[:2] == self._contact[:2])
                    same_pid_popup = False
                    if not same_owner and owner and self._contact and owner[1] == self._contact[1]:
                        try:
                            from utils.windows_input import get_class_name
                            cls = get_class_name(owner[0])
                        except Exception:
                            cls = ""
                        if cls in _POPUP_WINDOW_CLASSES or bool(getattr(view.target, "menu_open", False)):
                            same_pid_popup = True
                    if (not owner or (not same_owner and not same_pid_popup)
                            or desk.BLOCKED.search(owner[2]) or desk.BLOCKED.search(owner[3])):
                        raise win.StaleTarget("The target window changed before the click.")
                    if not same_pid_popup and not popup_target:
                        live_risk, live_field = _probe_control(view, dest, owner)
                        if (live_risk, live_field) != (sampled_risk, sampled_field):
                            raise win.StaleTarget("The control changed under the pointer.")
                        self.last_field = live_field
                    else:
                        self.last_field = None
                    self.arrived(dest)
                return win.click_point(hit.center, self.valid, arrived, gesture)
            result = win.dispatch(hit, self.valid, self.arrived, gesture)
            if hit.role in ("edit", "combobox") or cmd.verb == "el_focus":
                self.last_field = desk.InputField.selected(hit)
            return result

    def _keyboard_guard(self, expected, field=None, *, allow_popup=False):
        """Re-check the destination even while the OS is waiting for keys to be released."""
        def valid():
            if not self.valid():
                return False
            if field is not None and not allow_popup and (desk.focused(expected) != field or not self.valid()):
                return False
            live = self.c.desktop.foreground()
            if not live:
                return False
            if allow_popup:
                return desk.same(live, expected) or live.pid == expected.pid
            return desk.same(live, expected) and (not expected.focus or expected.focus == live.focus)
        return valid

    def finish(self, status, detail="", *, reply_kind="", unverified=False):
        with self.c.lock:
            if self.c.request is self.job:
                clean = detail.strip()[:1200] if reply_kind in ("reply", "question") else " ".join(detail.split())[:1200]
                clean = scrub(clean)
                self.c.task_detail = clean
                if unverified:
                    # Do not paint the old success card over this failure.
                    self.c.conversation.clear()
                    self.c.clear_annotations()
                    self.c.heard = ""
                    self.job.answer_kind = "unverified"
                if reply_kind and hasattr(self.c, "record_conversation"):
                    self.c.record_conversation(
                        goal=self.goal,
                        kind=reply_kind,
                        reply=clean,
                        steps=self.history,
                    )
                self.c._finish(self.job, status)

    @staticmethod
    def _structural_outcomes(before, after):
        outcomes = []
        before_wins = {
            (r.get("app"), r.get("screen"), r.get("title")): r
            for r in (before.prompt.get("open_windows") or ())
            if isinstance(r, dict) and r.get("active") and not r.get("minimized")
        }
        after_wins = list(after.prompt.get("open_windows") or ())
        for row in after_wins:
            # Another app entering fullscreen is not a result of this action.
            if not isinstance(row, dict) or not row.get("active") or row.get("minimized"):
                continue
            key = (row.get("app"), row.get("screen"), row.get("title"))
            prev = before_wins.get(key)
            if prev is None:
                # Match by (app, screen) when title changes on fullscreen/navigation.
                prev = next(
                    (r for r in (before.prompt.get("open_windows") or ())
                     if isinstance(r, dict) and r.get("active") and r.get("app") == row.get("app") and r.get("screen") == row.get("screen")),
                    None,
                )
            app_name = row.get("app", "")
            screen_num = row.get("screen", "")
            if row.get("fullscreen") and not (prev and prev.get("fullscreen")):
                outcomes.append(f"Fullscreen active on screen {screen_num} ({app_name})")
            elif not row.get("fullscreen") and (prev and prev.get("fullscreen")):
                outcomes.append(f"Exited fullscreen on screen {screen_num} ({app_name})")
            if row.get("maximized") and not (prev and prev.get("maximized")):
                outcomes.append(f"Window maximized on screen {screen_num} ({app_name})")
        if after.target and not desk.same(before.target, after.target):
            outcomes.append(f"Active window switched to {after.target.app}")
        if (before.target_bounds and after.target_bounds
                and before.target_bounds != after.target_bounds
                and desk.same(before.target, after.target)):
            outcomes.append(f"Window geometry updated for {after.target.app}")
        return outcomes

    def _apply_annotations(self, view, items):
        if not items:
            return ""
        with self.c.lock:
            if self.c.request is not self.job or self.job.cancelled.is_set():
                return ""
            previous = getattr(self.c, "annotations", None)
            existing = list(previous or ())
        updated, summary = ann.apply_annotations(existing, items, view, budget=self.draw_budget)
        if hasattr(self.c, "set_annotations"):
            if not self.c.set_annotations(updated, ttl=ann.ANNOTATION_TTL_SECONDS, observation=view,
                                          owner=self.job, previous=previous):
                return ""
        if summary:
            self.drew_annotations = bool(updated)
        return summary

    def _set_batch_progress(self, step: int, total: int, label: str = "") -> None:
        if hasattr(self.c, "set_batch_progress"):
            self.c.set_batch_progress(step, total, label)

    def _set_uipi_notice(self, message: str) -> None:
        if hasattr(self.c, "set_elevated_notice"):
            self.c.set_elevated_notice(_format_uipi_notice(message))

    def _finalize_post_settle(self, current, after, primary_verb, action_text, expected_text, observed_text,
                              *, verified=False, owner=None):
        if primary_verb not in ("wait", "inspect", "note", "move"):
            self.last_owner = owner or task_evidence.identity(current.target)
        changed, delta = task_evidence.compare(current, after, owner=self.last_owner)
        if (self.autonomous and not changed and not verified
                and not observed_text.startswith("Shortcut sent · Clipboard")
                and primary_verb not in ("wait", "inspect", "note", "move") and self.valid()):
            # One bounded late-settle re-observe for async page/app rendering.
            if not self.job.cancelled.wait(.30) and self.valid():
                after = self.observe()
                changed, delta = task_evidence.compare(current, after, owner=self.last_owner)
        if not desk.same(current.target, after.target) and after.target:
            self.last_owner = task_evidence.identity(after.target)
        foreground = self.last_owner in (None, task_evidence.identity(after.target))
        structural = self._structural_outcomes(current, after) if foreground else []
        if structural:
            self.verified_outcomes.extend(structural)
        if primary_verb != "move" and (primary_verb != "wait" or changed or structural):
            self.last_structural_change = bool(structural)
            self.last_visual_delta = delta if delta is not None else 0.
            self.max_visual_delta = max(getattr(self, "max_visual_delta", 0.0), self.last_visual_delta)
        if structural and not changed:
            changed = True
        if primary_verb == "scroll" and (not changed or (delta is not None and delta < 0.0005 and not structural)):
            if "page did not move" not in observed_text.casefold():
                target_app = (
                    (self._contact[2] if self._contact and len(self._contact) > 2 and self._contact[2] else "")
                    or (after.target.app if after.target else "active window")
                )
                observed_text = (
                    f"{observed_text} on {target_app} — Scroll reached boundary or missed scrollable pane "
                    "(page did not move); do not repeat same scroll; scroll inside the target window or use press ctrl+f"
                )
        if primary_verb != "move":
            if changed or verified:
                self.recent.clear()
                self.recent_points.clear()
            if primary_verb != "wait" or changed:
                self.last_changed = changed or verified
                if self.last_changed:
                    self.any_changed = True
        self.history.append(dict(action=action_text, expected=expected_text, observed=observed_text,
                                 screen_changed=changed))
        return after

    def _batch_foreground(self, view, previous):
        """Bind follow-up input to the intended window, including after focus changes."""
        def wait(delay):
            if self.job.cancelled.wait(delay) or not self.valid():
                raise Unavailable("Task stopped.")

        verb = previous.verb
        if verb == "open":
            requested = previous.args["text"]
            deadline = time.monotonic() + 1.8
            while True:
                wait(.10)
                opened = self.c.desktop.foreground()
                if opened and _matches_opened_app(requested, opened.app):
                    break
                if time.monotonic() >= deadline:
                    raise _BatchStepAbort("The requested app did not come to the foreground.")
            wait(.40 if opened.app.casefold() in ("calculator", "settings") else .20)
            expected = (opened.hwnd, opened.pid)
        else:
            if verb in ("window", "click", "double", "el_press", "el_focus"):
                wait(.12)
            elif verb == "press":
                combo = tuple(previous.args.get("keys") or ())
                if combo == ("control", "s"):
                    wait(.25)
                elif combo == ("control", "t"):
                    wait(.15)
                elif combo in (("control", "l"), ("option", "d")):
                    wait(.08)
                else:
                    wait(.06)
            elif verb in ("type", "el_type"):
                wait(.06)
            if verb in ("click", "double") and view.scope in ("desktop", "zoom"):
                expected = self._contact[:2] if self._contact else None
            else:
                expected = (view.target.hwnd, view.target.pid) if view.target else None
        live = self.c.desktop.foreground()
        if not live or (live.hwnd, live.pid) != expected:
            allow_save_as_modal = bool(
                getattr(self, "full_desktop", False)
                and verb == "press"
                and tuple(previous.args.get("keys") or ()) == ("control", "s")
                and _is_same_app_modal_dialog(live, view.target)
            )
            if not allow_save_as_modal:
                raise _BatchStepAbort("Foreground window changed unexpectedly. Inspect the new screen.")
        if desk.BLOCKED.search(live.app):
            raise _BatchStepAbort("Protected window took focus.")
        if (verb in ("wait", "note", "type", "move") and view.target.focus
                and live.focus != view.target.focus):
            raise _BatchStepAbort("The focused control changed. Inspect the new screen.")
        return live

    def _check_batch_targets(self, view, commands):
        """Validate physical destinations before the first input, including monitor gaps."""
        if len(commands) < 2:
            return
        skip_review_checks = getattr(self, "approval_mode", "dangerous") == "none"
        for index, cmd in enumerate(commands):
            args = cmd.args
            if cmd.verb == "open" and index < len(commands)-1 and desk.link(args["text"]):
                raise Unavailable("Inspect the browser after opening an address before sending more input.")
            if not skip_review_checks and permissions.environment_review(cmd, view.target):
                raise Unavailable("This action requires a single reviewed step.")
            if not skip_review_checks and permissions.activation(cmd) and any(h.focused and permissions.sensitive_control(h)
                                                   for h in view.hits.values()):
                raise Unavailable("The focused control requires a single reviewed step.")
            if cmd.verb == "drag":
                drop = view.pixel(args["x2"], args["y2"])
                if not skip_review_checks and (_risk_at(view, drop) or (getattr(view, "window_bounds", None) is not None
                                            and _live_risk_at(view, drop, win.window_at(drop)))):
                    raise Unavailable("The drop target requires a single reviewed step.")
                point = view.pixel(args["x1"], args["y1"])
            elif cmd.verb in ("click", "double", "move") or (
                    cmd.verb == "scroll" and (args["x"] or args["y"])):
                point = view.pixel(args["x"], args["y"])
            else:
                continue
            if not skip_review_checks and cmd.verb in ("click", "double", "drag") and (
                    _risk_at(view, point) or (getattr(view, "window_bounds", None) is not None
                                              and _live_risk_at(view, point, win.window_at(point)))):
                raise Unavailable("This control requires a single reviewed step.")

    def _run_batch(self, current, batch_cmds, answer):
        """Execute a pre-validated multi-step batch with per-step guards and zero auto-retry."""
        total = len(batch_cmds)
        batch_view = current
        completed_cmds = []
        completed_results = []
        last_cmd = None
        last_mutating_cmd = None
        last_owner = None
        aborted_msg = ""
        hover_revealed = False
        final_verified = False

        try:
            for idx, step_cmd in enumerate(batch_cmds):
                self._set_batch_progress(idx + 1, total, task_batch.action_label(step_cmd))
                if idx > 0:
                    if not self.valid() or not win._wait_free(self.valid):
                        raise Unavailable("Task stopped.")
                    try:
                        live_fg = self._batch_foreground(batch_view, last_cmd)
                    except _BatchStepAbort as exc:
                        aborted_msg = f"Ran 1..{idx}, skipped {idx + 1} ({step_cmd.verb}): {exc}"
                        break
                    with self.c.lock:
                        self.job.delivered = None
                        self.job.changing_window = False
                        self.job.target = live_fg
                    batch_view = replace(batch_view, target=live_fg,
                                         hits=batch_view.hits if desk.same(live_fg, batch_view.target) else {})

                if step_cmd.verb == "note":
                    if len(self.notes) < MAX_NOTES:
                        self.notes.append(step_cmd.args["text"])
                        res = f"Saved note ({len(self.notes)}/{MAX_NOTES})"
                    else:
                        res = f"Scratchpad full ({MAX_NOTES}/{MAX_NOTES})"
                else:
                    try:
                        res = self.act(batch_view, step_cmd, answer, after_hover=hover_revealed)
                    except (win.StaleTarget, Unavailable, _BatchStepAbort) as exc:
                        with self.c.lock:
                            self.job.changing_window = False
                        if _is_uipi_error(str(exc)):
                            self._set_uipi_notice(str(exc))
                        if idx == 0 and not completed_cmds:
                            raise
                        if not self.valid():
                            raise Unavailable("Task stopped.") from None
                        aborted_msg = (
                            f"Ran 1..{idx} ({'; '.join(c.as_written for c in completed_cmds)}); "
                            f"skipped {idx + 1} ({step_cmd.as_written}): {exc}"
                        )
                        break

                self.trace.action(step_cmd.verb)
                completed_cmds.append(step_cmd)
                completed_results.append(res)
                last_cmd = step_cmd
                if step_cmd.verb == "move":
                    hover_revealed = True
                elif step_cmd.verb not in ("wait", "note"):
                    hover_revealed = False
                if step_cmd.verb not in ("wait", "inspect", "move", "note"):
                    self.mutations += 1
                    last_mutating_cmd = step_cmd
                    last_owner = self._contact[:2] if self._contact else task_evidence.identity(batch_view.target)
                    final_verified = res.startswith("Verified · ")
                if res.startswith("Verified · "):
                    self.verified_outcomes.append(res)
        finally:
            self.trace.batch(interrupted=len(completed_cmds) < total)
            self._set_batch_progress(0, 0, "")

        action_text = " ; ".join(c.as_written for c in batch_cmds)
        if aborted_msg:
            observed_text = aborted_msg
        else:
            observed_text = f"Ran {total}/{total} steps: " + " → ".join(completed_results)

        settle_cmd = last_mutating_cmd or (completed_cmds[-1] if completed_cmds else None)
        if settle_cmd is None or settle_cmd.verb == "note":
            self.history.append(dict(action=action_text, expected=answer["expect"],
                                     observed=observed_text, screen_changed=False))
            return current

        nav_batch = (
            any(c.verb == "press" and tuple(c.args.get("keys") or ()) in (("control", "t"), ("control", "l"), ("option", "d"))
                for c in completed_cmds)
            and any(c.verb in ("type", "el_type") for c in completed_cmds)
            and any(c.verb == "press" and tuple(c.args.get("keys") or ()) == ("return",) for c in completed_cmds)
        )
        if nav_batch:
            try:
                after = self.settle(settle_cmd, current, extra_wait=1.0)
            except TypeError:
                after = self.settle(settle_cmd, current)
        else:
            after = self.settle(settle_cmd, current)
        return self._finalize_post_settle(
            current, after, settle_cmd.verb, action_text, answer["expect"], observed_text,
            verified=final_verified, owner=last_owner,
        )

    def _completion_evidence(self, view, evidence):
        if not evidence or (self.mutations and not (self.last_changed or getattr(self, "any_changed", False))):
            return ""
        focused = bool(self.full_desktop and self.mutations)
        foreground = self.last_owner in (None, task_evidence.identity(view.target))
        if focused and foreground and task_evidence.window_claim(view, evidence) is False:
            return ""
        if view.corroborates(evidence, verified_outcomes=self.verified_outcomes,
                             focused=focused, owner=self.last_owner):
            return "screen"
        if not self.autonomous:
            return ""
        if not self.mutations and self.drew_annotations and self.c.annotations:
            return "marks"
        if (foreground and self.mutations and self.last_structural_change
                and task_evidence.simple_window_claim(view, evidence)):
            return "screen"
        # Visual media / enlarged image / lightbox completion: accept when a real
        # mutation produced a large (>=10%) pixel delta, no digits or negative
        # qualifiers appear in the claim, and the goal/screen matches a media view.
        peak_delta = max(self.last_visual_delta, getattr(self, "max_visual_delta", 0.0))
        ev_tokens = set(re.findall(r"[^\W_]+", str(evidence or "").casefold()))
        if (
            self.mutations > 0
            and peak_delta >= 0.10
            and _VISUAL_MEDIA_CLAIM.search(evidence)
            and not re.search(r"\d", evidence)
            and not (ev_tokens & desk._RESULT_QUALIFIERS)
            and (
                len(view.prompt.get("controls") or ()) <= 8
                or bool(_VISUAL_MEDIA_CLAIM.search(self.goal))
            )
        ):
            return "visual"
        return ""

    def _complete(self, current, evidence):
        reason = self._completion_evidence(current, evidence)
        if not reason and self.autonomous and self.mutations and self.valid():
            # The planner has declared itself done. Allow one local check for
            # late-rendering results. Do not buy another turn or replay input.
            if not self.job.cancelled.wait(.16) and self.valid():
                after = self.observe()
                if desk.same(current.target, after.target):
                    changed, delta = task_evidence.compare(current, after, owner=self.last_owner)
                    structural = (self._structural_outcomes(current, after)
                                  if self.last_owner in (None, task_evidence.identity(after.target)) else ())
                    self.last_changed |= bool(changed or structural)
                    if self.last_changed:
                        self.any_changed = True
                    self.last_structural_change |= bool(structural)
                    self.last_visual_delta = max(self.last_visual_delta, delta or 0.)
                    self.max_visual_delta = max(getattr(self, "max_visual_delta", 0.0), self.last_visual_delta)
                    reason = self._completion_evidence(after, evidence)
        if not reason:
            if self.last_visual_delta >= .015:
                self.trace.evidence("visual")
            return self.finish("Could not verify the final action. Check the app.", unverified=True)
        self.trace.evidence(reason)
        unit = "action" if self.mutations == 1 else "actions"
        return self.finish(f"{self.route} reports completion · {self.mutations} {unit}", evidence, reply_kind="done")

    def _ask_turn(self, current):
        """One fresh observation and one reply. No action handlers or retries are reachable."""
        self.stage("checking", "Preparing an answer", activity="plan")
        answer, current = self._plan_with_failover(current, [])
        if answer.get("steps") or answer.get("review"):
            raise Unavailable("Ask only blocked an action. No input sent.")
        command = parse_action(answer, current)
        if command.verb not in ("reply", "say"):
            raise Unavailable("Ask only can answer questions. Choose End Ask to control apps.")
        text = command.args["text"]
        if asks_for_secret(text) or scrub(answer) != answer:
            raise Unavailable("Sensitive answer hidden. Keep account information private.")
        if answer.get("annotations") and self.valid():
            self._apply_annotations(current, answer["annotations"])
        with self.c.lock:
            if not self.valid():
                raise Unavailable("The question was interrupted. No input sent.")
            kind = "question" if command.verb == "say" else "reply"
            return self.finish(f"{self.route} replied · Ask only", text, reply_kind=kind)

    def _guide_turn(self, current):
        """Return one hint for a fresh observation. No dispatch, batch or action retries."""
        guide = self.guide
        if not self.job.refresh_hint and len(guide.hints) >= MAX_GUIDE_STEPS:
            raise Unavailable("Guide limit reached. End this guide to start a new one.")
        self.stage("checking", "Preparing the next hint", activity="plan")
        answer, current = self._plan_with_failover(current, [])
        command = parse_action(answer, current)
        hint, marks = resolve_hint(command, answer, current)
        with self.c.lock:
            if not self.valid():
                raise Unavailable("The guide was interrupted. No input sent.")
            guide.add(hint, self.c.clock(), refresh=self.job.refresh_hint)
        if marks:
            if marks[0].get("kind") == "step":
                marks[0]["stepNumber"] = max(1, min(9, guide.cursor + 1))
            else:
                marks[0]["text"] = f"{guide.cursor + 1}  ·  " + marks[0]["text"]
            self._apply_annotations(current, marks)
        with self.c.lock:
            if not self.valid():
                raise Unavailable("The guide was interrupted. No input sent.")
            if marks and not self.c.annotations:
                guide.notice = "Target unavailable · Use the text or check the screen again."
            self.job.answer_kind = "guide"
            self.c._finish(self.job, "Guide complete" if guide.complete else f"Guide · Step {guide.cursor+1}")

    def run(self):
        job = self.job
        with self.c.lock:
            if not self.valid():
                raise Unavailable("Enable autonomous tasks first.")
            if hasattr(self.c, "clear_annotations"):
                if self.guide or self.ask_only:
                    self.c.clear_annotations()
                else:
                    try:
                        self.c.clear_annotations(keep_pinned=True)
                    except TypeError:
                        self.c.clear_annotations()
            if hasattr(self.c, "set_batch_progress"):
                self.c.set_batch_progress(0, 0, "")
            if hasattr(self.c, "set_elevated_notice"):
                self.c.set_elevated_notice("")
            if self.full_desktop and (job.target is None or getattr(job.target, "pid", None) == os.getpid()):
                live_fg = self.c.desktop.foreground()
                if live_fg and getattr(live_fg, "pid", None) != os.getpid():
                    job.target = live_fg
            job.task = self
            job.intent = Intent("question" if self.ask_only else "guide" if self.guide else "desktop task")
            job.route += " · " + self.route
            self.c.task_detail = ""
        if not self.ask_only and not self.guide and hasattr(self.c, "_maybe_start_bg_listener"):
            self.c._maybe_start_bg_listener(job)
        current = self.observe()
        # Stage-B capability-aware vision promotion (strictly before any planning or mutation):
        # if Turn 1 landed on a UIA-sparse browser/Electron/media canvas while on a non-vision route,
        # promote to the highest-ranked eligible vision route (respecting pinned mode & Paid Opt-In).
        if not self.full_desktop and not self.share_image and self.mutations == 0 and self.route_id:
            sparse, _ = agent_routing.task_prefers_vision(
                self.goal,
                controls_count=len(current.prompt.get("controls") or ()),
                app=str(current.prompt.get("app") or ""),
            )
            if sparse and hasattr(self.c, "route_availability") and hasattr(self.c, "route_health_map"):
                avail = self.c.route_availability(force=False)
                health_map = self.c.route_health_map(avail)
                cfg = getattr(self.c, "agent_routing", agent_routing.default_agent_routing())
                promoted, v_notice = agent_routing.select_preferred_route(
                    cfg, avail, health_map, prefer_vision=True, gemini_images=self.c.assistant.vision
                )
                promoted_has_vision = agent_routing.route_supports_vision(promoted) and (
                    promoted not in agent_routing.GEMINI_ROUTES or self.c.assistant.vision
                )
                if promoted and promoted != self.route_id and promoted_has_vision:
                    self.vision_preferred = True
                    self.trace.set_vision_preferred(True)
                    self._apply_route(promoted)
                    self.trace.set_route(self.route_id, self.model)
                    if hasattr(self.c, "set_vision_notice"):
                        self.c.set_vision_notice("")
                    current = self.observe()
                elif v_notice and hasattr(self.c, "set_vision_notice"):
                    self.vision_preferred = True
                    self.trace.set_vision_preferred(True)
                    self.c.set_vision_notice(v_notice)
        if self.ask_only:
            return self._ask_turn(current)
        if self.guide:
            return self._guide_turn(current)
        for turn in range(LIMIT+1):
            self.stage("checking", "Choosing the next action", activity="plan")
            try:
                if self.notes:
                    answer, current = self._plan_with_failover(current, self.history, notes=self.notes)
                else:
                    answer, current = self._plan_with_failover(current, self.history)
            except task_model.BadStepsFormat as exc:
                if getattr(self, "batch_recoveries", 0) >= 5 or not self.valid():
                    raise
                self.recoveries += 1
                self.batch_recoveries = getattr(self, "batch_recoveries", 0) + 1
                self.history.append(dict(
                    action="(malformed steps)",
                    expected="",
                    observed=(
                        f"Invalid batch steps (no input sent): {exc} "
                        "Return ONE single-line action with steps: [] (zero extra steps)."
                    ),
                    screen_changed=False,
                ))
                continue
            raw_steps = list(answer.get("steps") or ())
            raw_lines = [answer["action"], *raw_steps]
            permissions.reject_sensitive_lines(raw_lines)
            try:
                if self.approval_mode == "always" and len(raw_lines) > 1:
                    raise Unavailable(
                        "Approval mode is set to 'Every action' — send ONE single-line action per turn with steps: []."
                    )
                batch_review_fn = (lambda *a, **kw: False) if self.approval_mode == "none" else review_needed
                batch_cmds = task_batch.validate_batch(
                    raw_lines,
                    current,
                    self.goal,
                    parse_action,
                    batch_review_fn,
                    autonomous=self.autonomous,
                    answer_review=(False if self.approval_mode == "none" else bool(answer.get("review"))),
                    last_field=self.last_field,
                    key_resolver=desk.resolve_keys,
                    valid_text_fn=desk._valid_type_text,
                    draw_verbs=ann.FREEFALL_DRAW_VERBS,
                )
                self._check_batch_targets(current, batch_cmds)
            except permissions.SensitiveInstruction:
                raise
            except Unavailable as exc:
                msg = str(exc).casefold()
                can_recover_batch = len(raw_lines) > 1
                if can_recover_batch:
                    if getattr(self, "batch_recoveries", 0) >= 5 or not self.valid():
                        raise
                    self.batch_recoveries = getattr(self, "batch_recoveries", 0) + 1
                elif (not self.autonomous or self.recoveries >= 3 or not self.valid()
                        or not any(token in msg for token in RECOVERABLE_ERRORS)):
                    raise
                self.recoveries += 1
                if len(raw_lines) > 1 and not self.autonomous:
                    obs_msg = f"Invalid batch (no input sent): {exc} Return one valid single-line action with steps=[]."
                elif len(raw_lines) > 1:
                    obs_msg = (
                        f"Invalid batch (no input sent): {exc} Never put two click or type #N actions in one turn — "
                        "return ONE single-line action with steps: [] now."
                    )
                else:
                    obs_msg = f"Invalid action (no input sent): {exc} Return one valid single-line action."
                self.history.append(dict(
                    action=" ; ".join(str(x) for x in raw_lines if str(x or "").strip()),
                    expected=answer.get("expect", ""),
                    observed=obs_msg,
                    screen_changed=False,
                ))
                continue

            if len(batch_cmds) > 1:
                if turn == LIMIT:
                    break
                self._apply_annotations(current, answer.get("annotations") or ())
                identity = (current.target.pid, current.target.hwnd) if current.target else None
                batch_sig = (identity, "batch", tuple((c.verb, c.raw.casefold()) for c in batch_cmds))
                if self.recent[batch_sig] >= 1 or self.attempts[batch_sig] >= 2:
                    if self.autonomous and self.recoveries < 3 and self.valid():
                        self.recoveries += 1
                        after = self.observe()
                        self.history.append(dict(
                            action=" ; ".join(c.as_written for c in batch_cmds),
                            expected=answer["expect"],
                            observed="Already performed that batch earlier (no input sent). Proceed to the next uncompleted step.",
                            screen_changed=False,
                        ))
                        current = after
                        continue
                    return self.finish("Task stopped · Repeated step without progress")
                first_cmd = batch_cmds[0]
                if first_cmd.verb in ("click", "double") and current.image is not None:
                    pt = (current.scope, current.bounds, first_cmd.verb, first_cmd.args.get("button", "left"),
                          first_cmd.args["x"], first_cmd.args["y"])
                    near_count = sum(1 for sc, bnd, v, btn, px, py in self.recent_points
                                     if (sc, bnd, v, btn) == pt[:4] and max(abs(px - pt[4]), abs(py - pt[5])) <= 24)
                    cell = (current.scope, current.bounds, first_cmd.verb, first_cmd.args.get("button", "left"),
                            first_cmd.args["x"] // 12, first_cmd.args["y"] // 12)
                    if near_count >= 2 or self.spatial_clicks[cell] >= 5:
                        return self.finish("Task stopped · Repeated click without progress")
                    self.recent_points.append(pt)
                    self.spatial_clicks[cell] += 1
                self.recent[batch_sig] += 1
                self.attempts[batch_sig] += 1
                try:
                    act_t0 = time.monotonic()
                    current = self._run_batch(current, batch_cmds, answer)
                    act_ms = max(0, int(round((time.monotonic() - act_t0) * 1000.0)))
                    last_h = self.history[-1] if self.history else {}
                    self.run_log.record_turn(
                        turn_index=turn + 1,
                        route_id=self.route_id or self.provider,
                        model=self.model,
                        observe_ms=self._last_observe_ms,
                        plan_ms=self._last_plan_ms,
                        action_ms=act_ms,
                        review_ms=self._last_review_ms,
                        actions=[{"verb": c.verb, "raw": c.as_written} for c in batch_cmds],
                        expect=answer.get("expect", ""),
                        review_triggered=self._last_review_triggered,
                        review_reason=self._last_review_reason,
                        changed=bool(last_h.get("screen_changed", False)),
                        outcome=str(last_h.get("observed") or ""),
                    )
                except win.StaleTarget:
                    with self.c.lock:
                        self.job.changing_window = False
                    if self.refreshes >= 2 or not self.valid():
                        raise
                    self.refreshes += 1
                    after = self.observe()
                    changed, _ = task_evidence.compare(current, after, owner=self._contact[:2] if self._contact else None)
                    self.history.append(dict(
                        action=" ; ".join(c.as_written for c in batch_cmds),
                        expected=answer["expect"],
                        observed="Target moved before batch started. No action sent. Reassess the new screen.",
                        screen_changed=changed,
                    ))
                    if changed:
                        self.recent.clear()
                        self.recent_points.clear()
                        self.attempts[batch_sig] -= 1
                    current = after
                except Unavailable as exc:
                    with self.c.lock:
                        self.job.changing_window = False
                    msg = str(exc).casefold()
                    if _is_uipi_error(msg):
                        self._set_uipi_notice(str(exc))
                    if (not self.autonomous or self.job.delivered is not None
                            or self.recoveries >= 3 or not self.valid()
                            or not any(token in msg for token in RECOVERABLE_ERRORS)):
                        raise
                    self.recoveries += 1
                    after = self.observe()
                    self.history.append(dict(
                        action=" ; ".join(c.as_written for c in batch_cmds),
                        expected=answer["expect"],
                        observed=f"Error before batch started (no input sent): {exc} Try a different approach.",
                        screen_changed=False,
                    ))
                    current = after
                continue

            cmd = batch_cmds[0]
            ann_summary = self._apply_annotations(current, answer.get("annotations") or ())
            if cmd.verb in ann.FREEFALL_DRAW_VERBS:
                try:
                    draw_item = ann.from_freefall_command(cmd, current)
                    obs = self._apply_annotations(current, [draw_item]) or "Updated on-screen annotations"
                except ValueError as exc:
                    obs = f"Invalid annotation (no input sent): {exc}"
                self.history.append(dict(action=cmd.as_written, expected=answer["expect"],
                                         observed=obs, screen_changed=True))
                continue
            if cmd.verb == "say":
                if current.prompt.get("elevated_windows") and _is_uipi_error(cmd.args["text"]):
                    self._set_uipi_notice(cmd.args["text"])
                return self.finish("Task paused · More information needed", cmd.args["text"], reply_kind="question")
            if cmd.verb == "reply":
                if current.prompt.get("elevated_windows") and _is_uipi_error(cmd.args["text"]):
                    self._set_uipi_notice(cmd.args["text"])
                return self.finish(f"{self.route} replied", cmd.args["text"], reply_kind="reply")
            if cmd.verb == "note":
                if len(self.notes) < MAX_NOTES:
                    self.notes.append(cmd.args["text"])
                    obs = f"Saved note ({len(self.notes)}/{MAX_NOTES})"
                else:
                    obs = f"Scratchpad full ({MAX_NOTES}/{MAX_NOTES}); use your saved notes to act."
                self.history.append(dict(action=cmd.as_written, expected=answer["expect"],
                                         observed=obs, screen_changed=False))
                continue
            if cmd.verb == "done":
                return self._complete(current, cmd.args["text"].strip())
            if turn == LIMIT:
                break
            # Adapt Freefall Brain._repeats and _after_repeat to one action per turn.
            identity = (current.target.pid, current.target.hwnd) if current.target else None
            if cmd.verb.startswith("el_"):
                hit = current.hits[cmd.args["el"]]
                action = (cmd.verb, cmd.args.get("button", "left"), hit.identity, hit.name, hit.state, cmd.args.get("text"))
            else:
                action = (cmd.verb, cmd.raw.casefold() if cmd.verb != "wait" else "")
            signature = (identity, action)
            # Carets, spinners and unrelated animation can change the picture
            # without advancing a task. Never enter the same text twice.
            maximum = (
                1 if cmd.verb in ("el_type", "type")
                else 8 if cmd.verb == "el_press"
                else 6 if cmd.verb in ("scroll", "press")
                else 3
            )
            if (self.recent[signature] >= (2 if cmd.verb == "wait" else 1)
                    or self.attempts[signature] >= maximum):
                if self.autonomous and self.recoveries < 3 and self.valid():
                    self.recoveries += 1
                    after = self.observe()
                    self.history.append(dict(
                        action=cmd.as_written,
                        expected=answer["expect"],
                        observed="Already performed that step earlier (no input sent). Look at the full desktop and proceed to the next uncompleted step.",
                        screen_changed=False,
                    ))
                    current = after
                    continue
                return self.finish("Task stopped · Repeated step without progress")
            if cmd.verb in ("click", "double") and current.image is not None:
                pt = (current.scope, current.bounds, cmd.verb, cmd.args.get("button", "left"),
                      cmd.args["x"], cmd.args["y"])
                near_count = sum(1 for sc, bnd, v, btn, px, py in self.recent_points
                                 if (sc, bnd, v, btn) == pt[:4] and max(abs(px - pt[4]), abs(py - pt[5])) <= 24)
                cell = (current.scope, current.bounds, cmd.verb, cmd.args.get("button", "left"),
                        cmd.args["x"] // 12, cmd.args["y"] // 12)
                if near_count >= 2 or self.spatial_clicks[cell] >= 5:
                    return self.finish("Task stopped · Repeated click without progress")
                self.recent_points.append(pt)
                self.spatial_clicks[cell] += 1
            self.recent[signature] += 1
            self.attempts[signature] += 1
            try:
                act_t0 = time.monotonic()
                result = self.act(current, cmd, answer)
                act_ms = max(0, int(round((time.monotonic() - act_t0) * 1000.0)))
            except win.StaleTarget:
                with self.c.lock:
                    self.job.changing_window = False
                # An animated page moved the control before any click, text
                # or drag was sent. Never replay a possibly delivered action.
                if self.refreshes >= 2 or not self.valid():
                    raise
                self.refreshes += 1
                after = self.observe()
                changed, _ = task_evidence.compare(current, after, owner=self._contact[:2] if self._contact else None)
                self.history.append(dict(action=cmd.as_written, expected=answer["expect"],
                                         observed="Target moved. No action sent. Reassess the new screen.",
                                         screen_changed=changed))
                if changed:
                    self.recent.clear()
                    self.recent_points.clear()
                    self.attempts[signature] -= 1
                current = after
                continue
            except Unavailable as exc:
                with self.c.lock:
                    self.job.changing_window = False
                # In autonomous mode, recover cleanly from non-delivered local
                # errors (such as a dead-zone point or unfocusable control) so
                # the planner can choose a different strategy on the next turn.
                msg = str(exc).casefold()
                if _is_uipi_error(msg):
                    self._set_uipi_notice(str(exc))
                if (not self.autonomous or self.job.delivered is not None
                        or self.recoveries >= 3 or not self.valid()
                        or not any(token in msg for token in RECOVERABLE_ERRORS)):
                    raise
                self.recoveries += 1
                after = self.observe()
                self.history.append(dict(action=cmd.as_written, expected=answer["expect"],
                                         observed=f"Error (no input sent): {exc} Try a different approach.",
                                         screen_changed=False))
                current = after
                continue
            self.trace.action(cmd.verb)
            if cmd.verb not in ("wait", "inspect", "move"):
                self.mutations += 1
            if result.startswith("Verified · "):
                self.verified_outcomes.append(result)
            if cmd.verb == "inspect":
                after = self.observe()
                self.history.append(dict(action=cmd.as_written, expected=answer["expect"],
                                         observed=result, screen_changed=True))
                current = after
                continue
            after = self.settle(cmd, current)
            current = self._finalize_post_settle(
                current, after, cmd.verb, cmd.as_written, answer["expect"], result,
                verified=result.startswith("Verified · "), owner=self._contact[:2] if self._contact else None,
            )
            last_h = self.history[-1] if self.history else {}
            self.run_log.record_turn(
                turn_index=turn + 1,
                route_id=self.route_id or self.provider,
                model=self.model,
                observe_ms=self._last_observe_ms,
                plan_ms=self._last_plan_ms,
                action_ms=act_ms,
                review_ms=self._last_review_ms,
                actions=[{"verb": cmd.verb, "raw": cmd.as_written}],
                expect=answer.get("expect", ""),
                review_triggered=self._last_review_triggered,
                review_reason=self._last_review_reason,
                changed=bool(last_h.get("screen_changed", False)),
                outcome=str(last_h.get("observed") or result),
            )
        self.finish("Task stopped · Step limit reached")
