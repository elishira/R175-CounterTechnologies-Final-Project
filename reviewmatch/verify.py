"""Check that a quote the model returned really appears in the review."""

import html
import re

_CHARS = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "–": "-", "—": "-", "−": "-", " ": " ",
})
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
_ELLIPSIS = re.compile(r"\.\.\.|…|\[\.\.\.\]")
_EDGE = " \"'.,;:!?-()[]"


def normalize(text):
    text = html.unescape(text or "")
    text = _TAG.sub(" ", text).translate(_CHARS).replace("…", "...")
    return _SPACE.sub(" ", text).strip().lower()


def quote_in_review(quote, review, min_len=3):
    """True if the quote (or each part of it, when the model joined parts with '...')
    appears in the review, ignoring case, spacing, HTML and curly quotes."""
    q = normalize(quote).strip(_EDGE)
    if len(q) < min_len:
        return False
    r = normalize(review)
    if q in r:
        return True
    parts = [p.strip(_EDGE) for p in _ELLIPSIS.split(q)]
    parts = [p for p in parts if p]
    return len(parts) > 1 and all(len(p) >= min_len and p in r for p in parts)
