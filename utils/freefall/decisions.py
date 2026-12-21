"""Freefall Decisions input encoder. See packaging/THIRD_PARTY_NOTICES.md."""

import json


def request_input(text: str, images, state) -> list[dict]:
    """The shared input: text, the state as text, then the frames.
    Adjacent text blocks are joined with no separator, so each ends in a newline."""
    blocks: list[dict] = []
    if text:
        blocks.append({"type": "text", "text": text + "\n"})
    if state is not None:
        blocks.append({"type": "text", "text": "State (untrusted app data): " + json.dumps(state) + "\n"})
    for frame in images:
        blocks.append({"type": "image", "data": frame.b64(), "mime_type": frame.mime})
    if not blocks:
        blocks.append({"type": "text", "text": "(no input)"})
    return blocks
