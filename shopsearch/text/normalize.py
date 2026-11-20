"""Text normalization applied before tokenization (SPEC §6): unicode, casing, units, whitespace."""

from __future__ import annotations

import re
import unicodedata

# 27 inch / 27 inches / 27-inch / 27" / 27'' / 27” / 27″  ->  27in
_INCH = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:inch(?:es)?\b|in\b|\"|''|”|″)",
    re.IGNORECASE,
)
_SPACES = re.compile(r"\s+")


def normalize_units(text: str) -> str:
    return _INCH.sub(r"\1in", text)


def normalize_text(text: str) -> str:
    """NFKC, normalized units, lower-case, single spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = normalize_units(text)
    return _SPACES.sub(" ", text.casefold()).strip()
