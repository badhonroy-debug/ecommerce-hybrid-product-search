"""Price and stock constraints written in the query text (docs/DECISIONS.md D-027).

"wireless keyboard under $50" -> max_price=50 and the retrieval text "wireless keyboard".
Retrievers and rerankers match topic words and ignore constraints, so constraints are pulled
out in code (exact, fast, no model) and applied as ordinary filters.

A number counts as a price only when it is unambiguous:
* it has a currency marker ("$50", "50 dollars", "50 usd", "50 bucks"), or
* it ends the query or is followed by a connector word ("under 50 with backlight"),
so "under 50 oz", "at least 4 stars", "over 2 seats" and "27 inch" are never read as prices.
Ranges need a currency marker or "between": "$20-$50", "between 20 and 50".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUM = r"(\d{1,6}(?:\.\d{1,2})?)"
_CUR_SUFFIX = r"(?:\s*(?:dollars?|usd|bucks)\b)?"
_MAX_WORDS = (
    r"under|below|less\s+than|cheaper\s+than|up\s+to|at\s+most|no\s+more\s+than|"
    r"max(?:imum)?|<=?|≤"
)
_MIN_WORDS = r"over|above|more\s+than|at\s+least|min(?:imum)?|>=?|≥"
_MAX = re.compile(rf"(?<!\w)(?:{_MAX_WORDS})\s*(\$)?\s*{_NUM}{_CUR_SUFFIX}", re.IGNORECASE)
_MIN = re.compile(rf"(?<!\w)(?:{_MIN_WORDS})\s*(\$)?\s*{_NUM}{_CUR_SUFFIX}", re.IGNORECASE)
_RANGE = re.compile(
    rf"(?<!\w)(between\s+)?(\$)?\s*{_NUM}\s*(?:-|\u2013|to|and)\s*(\$)?\s*{_NUM}{_CUR_SUFFIX}",
    re.IGNORECASE,
)
_STOCK = re.compile(r"(?<!\w)(?:in[\s-]stock|available\s+now|available\s+today)(?!\w)", re.I)
_SPACES = re.compile(r"\s+")
_FOLLOWING_WORD = re.compile(r"\s*([A-Za-z]+)")
# a bare number is a price only when the query ends there or one of these words follows
_CONNECTORS = frozenset(
    {"with", "for", "and", "or", "in", "that", "please", "only", "each", "but", "on", "max"}
)


@dataclass(frozen=True)
class QueryFilters:
    min_price: float | None = None
    max_price: float | None = None
    in_stock: bool | None = None
    phrases: tuple[str, ...] = ()  # the matched text, in query order

    def is_empty(self) -> bool:
        return self.min_price is None and self.max_price is None and self.in_stock is None


def _has_currency(match: re.Match[str]) -> bool:
    text = match.group(0).lower()
    return "$" in text or any(w in text for w in ("dollar", "usd", "buck"))


def _ends_cleanly(text: str, end: int) -> bool:
    rest = text[end:]
    if not rest.strip() or rest.lstrip()[:1] in {",", ".", ";", "!", "?", ")"}:
        return True
    word = _FOLLOWING_WORD.match(rest)
    return word is not None and word.group(1).lower() in _CONNECTORS


def _accepted(text: str, match: re.Match[str]) -> bool:
    return _has_currency(match) or _ends_cleanly(text, match.end())


def extract_query_filters(text: str) -> tuple[str, QueryFilters]:
    """Return (text without the constraint phrases, the constraints found)."""
    spans: list[tuple[int, int]] = []
    min_price: float | None = None
    max_price: float | None = None
    in_stock: bool | None = None

    def free(start: int, end: int) -> bool:
        return all(end <= s or start >= e for s, e in spans)

    for match in _RANGE.finditer(text):
        has_between = match.group(1) is not None
        if not (has_between or _has_currency(match)) or not _accepted(text, match):
            continue
        low, high = float(match.group(3)), float(match.group(5))
        if low <= high and free(*match.span()):
            min_price, max_price = low, high
            spans.append(match.span())
    for pattern, is_max in ((_MAX, True), (_MIN, False)):
        for match in pattern.finditer(text):
            if not free(*match.span()) or not _accepted(text, match):
                continue
            value = float(match.group(2))
            if is_max:
                max_price = value if max_price is None else min(max_price, value)
            else:
                min_price = value if min_price is None else max(min_price, value)
            spans.append(match.span())
    for match in _STOCK.finditer(text):
        if free(*match.span()):
            in_stock = True
            spans.append(match.span())

    spans.sort()
    phrases = tuple(_SPACES.sub(" ", text[s:e]).strip() for s, e in spans)
    remaining = text
    for start, end in reversed(spans):
        remaining = remaining[:start] + " " + remaining[end:]
    remaining = _SPACES.sub(" ", remaining).strip(" ,;")
    if min_price is not None and max_price is not None and min_price > max_price:
        min_price = max_price = None  # contradictory ("over 100 under 50"): ignore both
    return remaining, QueryFilters(min_price, max_price, in_stock, phrases)
