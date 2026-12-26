"""Agent descriptions and agent outputs are untrusted data.

They reach a model only inside a fence. `fence` guarantees that the content cannot
contain the fence's own opening or closing tag, even when it is disguised with
invisible characters or full-width brackets.
"""

import re
import unicodedata

TAG = "untrusted"
_TAG_LIKE = re.compile(r"[<＜‹]\s*/?\s*" + TAG, re.IGNORECASE)


def is_invisible(ch: str) -> bool:
    if ch in "\n\t":
        return False
    return unicodedata.category(ch) in {"Cf", "Cc", "Co", "Cs"} or "\ufe00" <= ch <= "\ufe0f"


def strip_invisible(text: str) -> str:
    return "".join(ch for ch in text.replace("\r\n", "\n") if not is_invisible(ch))


def fence(text: str, source: str) -> str:
    """Wrap untrusted text so a model can see exactly where it starts and stops."""
    body = _TAG_LIKE.sub(lambda m: "(" + m.group(0)[1:], strip_invisible(text))
    label = re.sub(r"[^\w .:-]", "", source)
    return f'<{TAG} source="{label}">\n{body}\n</{TAG}>'


def shorten(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
