"""OpenSky app/controls/numbers.js adapted for physical Windows UIA coordinates."""
from __future__ import annotations

import re

from utils.command_intents import normalized

LIMIT = 48
LIFETIME = 20
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
for tens in ("twenty", "thirty", "forty"):
    WORDS.extend([tens, *(tens + " " + word for word in WORDS[1:10])])


def command(text, active):
    words = normalized(text).strip(" .!?").removeprefix("please ")
    if words in ("next numbers", "more numbers", "next page of numbers") or active and words == "next page":
        return "next"
    if words in ("previous numbers", "previous page of numbers") or active and words == "previous page":
        return "previous"
    if re.fullmatch(r"(?:show|display) (?:the )?(?:numbers|numbered controls)", words):
        return "show"
    if re.fullmatch(r"(?:hide|clear|dismiss) (?:the )?numbers", words):
        return "hide"
    m = re.fullmatch(r"(?:click|choose|press|select|pick)(?: on)? (?:the )?(number |#)?(.*)", words)
    if not m:
        if active and (words in WORDS or words.isdigit() or words.startswith("number ")):
            return command("click " + words, True)
        return None
    value = m[2].replace("-", " ")
    if not m[1] and not active:
        return None
    if re.fullmatch("[1-9][0-9]?", value):
        index = int(value)
    else:
        index = WORDS.index(value) if value in WORDS else 0
    if not m[1] and value not in WORDS and not value.isdigit():
        return None
    return index if 0 < index <= LIMIT else 0


def layout(items, work, scale=1.0, *, all_pages=False):
    """Place badges beside controls first. Only badge positions reach Qt."""
    if all_pages:
        # Keep displaced controls for later pages, including overlapping centres.
        remaining = sorted(items, key=lambda h: (h.rect[1], h.rect[0]))
        pages = []
        while remaining:
            page = layout(remaining, work, scale)
            if not page:
                break
            pages.append(tuple(page))
            used = {id(h) for h, _, _ in page}
            remaining = [h for h in remaining if id(h) not in used]
        return pages
    left, top, right, bottom = work
    half = round(14 * scale)
    pad = half + round(2 * scale)
    if right-left < 2*pad or bottom-top < 2*pad:
        return []
    ordered = sorted(items, key=lambda h: (h.rect[1], h.rect[0]))
    rects = [(x, y, x+w, y+h) for x, y, w, h in (item.rect for item in ordered)]
    output, seen = [], set()

    def crowded(x, y):
        return any(abs(px-x) < 33*scale and abs(py-y) < 32*scale for _, px, py in output)

    def free(x, y):
        return (left+pad <= x <= right-pad and top+pad <= y <= bottom-pad
                and not crowded(x, y)
                and not any(x+half > l and x-half < r and y+half > t and y-half < b
                            for l, t, r, b in rects))

    for item, (l, t, r, b) in zip(ordered, rects):
        x, y = item.center
        if (x, y) in seen or not (left <= x < right and top <= y < bottom):
            continue
        beside = ((l-half-5, y), (r+half+5, y), (x, b+half+3), (x, t-half-3))
        pos = next((p for p in beside if free(*p)), None)
        if not pos:
            pos = max(left+pad, min(right-pad, l)), max(top+pad, min(bottom-pad, t))
            if crowded(*pos):
                continue
        seen.add(item.center)
        output.append((item, *pos))
        if len(output) >= LIMIT:
            break
    return output
