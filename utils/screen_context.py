"""Use the Freefall AX resolver on a fresh Windows UIA snapshot."""
from dataclasses import replace
import re

from utils.freefall import resolve as ax
from utils.screen_targets import _inside, matches, tokens

ROLES = {"button":"AXButton", "splitbutton":"AXMenuButton", "checkbox":"AXCheckBox",
         "combobox":"AXComboBox", "tabitem":"AXTab", "hyperlink":"AXLink", "menuitem":"AXMenuItem",
         "radiobutton":"AXRadioButton", "edit":"AXTextField", "text":"AXStaticText", "image":"AXImage",
         "treeitem":"AXDisclosureTriangle", "listitem":"AXRow", "dataitem":"AXCell", "slider":"AXSlider"}
CONTAINERS = {"group", "toolbar", "menubar", "menu", "document", "scrollbar"}
ICON_WORDS = {"gear": ("settings", "options", "preferences"), "cog": ("settings", "preferences"),
              "magnifying glass": ("search", "find"), "x": ("close", "dismiss"),
              "trash": ("delete", "remove"), "pencil": ("edit",), "hamburger": ("menu",),
              "three dots": ("more", "more options", "menu"), "plus": ("add", "new", "zoom in")}


def record(hit):
    x, y, w, h = hit.rect
    return dict(role=ROLES.get(hit.role, hit.role), title=hit.name, label=hit.help,
                id=re.sub(r"(?<=[a-z])(?=[A-Z])|[._-]+", " ", hit.automation),
                x=x, y=y, w=w, h=h, layer=hit.layer, hit=hit)


def interactive(hit):
    if hit.role in CONTAINERS or hit.role == "text":
        return False
    if hit.role == "custom":
        return bool(hit.raw_name or hit.help) and bool(hit.actions)
    return True


def reading_order(hit):
    return (round(hit.rect[1]/8), hit.rect[0])


def _nearest(rows, anchors, relation):
    scored = []
    for h in rows:
        for a in anchors:
            if h == a or h.window != a.window:
                continue
            dx, dy = (v-u for v, u in zip(h.center, a.center))
            gap_x = max(0, abs(dx)-(h.rect[2]+a.rect[2])/2)
            gap_y = max(0, abs(dy)-(h.rect[3]+a.rect[3])/2)
            if relation in ("above", "below", "beneath", "under"):
                if (dy < 0) != (relation == "above") or not dy or gap_x > 36:
                    continue
                cost = gap_y + 3*gap_x + .15*abs(dx)
            else:
                if relation in ("left of", "right of") and ((dx < 0) != (relation == "left of") or not dx):
                    continue
                cost = gap_x + 4*gap_y + .4*abs(dy)
            if cost <= 420:
                scored.append((cost + (0 if a.owner and a.owner == h.owner else 16), h))
    best = min((s for s, _ in scored), default=0)
    return list(dict.fromkeys(h for s, h in scored if s <= best + 3))


def _corner(rows, position, bounds):
    if not bounds:
        return []
    l, t, r, b = bounds
    x = r if "right" in position else l
    y = t if "top" in position else b
    points = [(abs(h.center[0]-x), abs(h.center[1]-y), h) for h in rows]
    points = [(dx+dy, h) for dx, dy, h in points if dx < (r-l)*.42 and dy < (b-t)*.42]
    best = min((cost for cost, _ in points), default=0)
    return [hit for cost, hit in points if cost <= best+4]


def context_match(query, snapshot, bounds=None):
    """Apply role, group, ordinal and positional evidence before fuzzy matching."""
    label = query.description
    rows = [h for h in snapshot if (not query.role or h.role == query.role)
            and (h.role not in CONTAINERS or query.role == h.role)]
    if query.desired is not None:
        rows = [h for h in rows if h.state is not None and (h.method == "toggle" or h.role == "checkbox")]
    if query.icon:
        rows = [h for h in rows if h.role in ("button", "image", "splitbutton", "menuitem", "hyperlink", "custom")]
    if query.context and query.relation in ("", "inside", "within", "under"):
        grouped = [h for h in rows if _inside(query.context, h.parent)]
        if grouped or query.relation != "under":
            rows = grouped
    direct = matches(replace(query, context=""), rows)
    if direct:
        rows = direct
    elif label not in ("dropdown", "drop down", "combo box", "button", "field", "slider", "icon", "image"):
        # Choose within the appropriate visual group, not the heading above it.
        words = ax.words(label)
        nth = next((ax.ORDINALS[w] for w in words if w in ax.ORDINALS), None)
        is_results = "result" in words and nth is not None
        if is_results:
            options = [h for h in rows if h.role in ("listitem", "dataitem", "hyperlink")]
            tagged = [h for h in options if "result" in ax.words(h.parent+" "+h.name)]
            rows = tagged or options
        variants = {label, *ICON_WORDS.get(label, ())}
        requested = {"".join(tokens(v)) for v in variants}
        candidates = [record(h) for h in rows]
        alias = [c["hit"] for c in candidates if any("".join(tokens(c[k])) in requested
                 for k in ("title","label","id") if c[k])]
        if alias:
            rows = alias
        elif nth is not None:
            # Give the original ordinal matcher the Win32 role-filtered group.
            if is_results:
                for c in candidates:
                    c["label"] = "result"
            match = ax.match_ax(label + (" item" if is_results else ""), candidates, .6)
            if not match and query.role and len(words) == 1 and candidates:
                ordered = sorted(rows, key=reading_order)
                return [ordered[nth-1 if nth != -1 else -1]] if nth <= len(ordered) else []
            rows = [match[0]["hit"]] if match else []
        else:
            content = [w for w in words if w not in ax.STOP and w not in ax.ROLE_WORDS]
            if not content:
                return []
            ranked = [(ax.score_candidate(content, None, c), c) for c in candidates]
            strong = [(s, c) for s, c in ranked if s >= .76 and
                      all(w in ax.words(ax.candidate_text(c)) for w in content)]
            if not strong:
                return []
            best = max(v for v, _ in strong)
            rows = [c["hit"] for s, c in strong if s >= best - .04 and not c["hit"].needs_review]
    if query.context and (query.relation not in ("", "inside", "within", "under") or
                          not any(_inside(query.context, h.parent) for h in rows)):
        anchors = [h for h in snapshot if tokens(h.name) == tokens(query.context)]
        rows = _nearest(rows, anchors, query.relation)
    if query.position:
        rows = _corner(rows, query.position, bounds)
    raised = [h for h in rows if h.layer]
    rows = raised or rows
    return list({h.center: h for h in sorted(rows, key=lambda h: (interactive(h), bool(h.method)))}.values())


def shortlist(query, rows, limit=32):
    """Select relevant controls locally. No values, IDs or rectangles leave Windows."""
    words = [w for w in ax.words(query.description) if w not in ax.STOP]
    ranked = []
    for h in rows:
        if not interactive(h) or h.anonymous or h.needs_review:
            continue
        if query.desired is not None and (h.state is None or h.method != "toggle"):
            continue
        if query.role and h.role != query.role:
            continue
        if query.context and not _inside(query.context, h.parent):
            continue
        score = ax.score_candidate(words, None, record(h)) + (.4 if h.layer else 0)
        ranked.append((score, h))
    ranked.sort(key=lambda row: -row[0])
    return sorted((h for _, h in ranked[:limit]), key=reading_order)
