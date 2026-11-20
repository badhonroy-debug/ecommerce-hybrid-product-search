"""SKU / model-number aware tokenizer for BM25 (SPEC §6).

Rules (all unit-tested):
* lower-case, unicode-normalized, units normalized (27 inch / 27-inch / 27" -> 27in)
* SKU tokens are kept whole AND split: BRD-ELE-10442 -> brd-ele-10442, brd, ele, 10442
* other hyphenated tokens containing a digit (model numbers) are kept whole, split, and joined:
  MX-400 -> mx-400, mx, 400, mx400
* other hyphenated words are kept whole and split: noise-cancelling -> noise-cancelling, noise,
  cancelling
* a small English stopword list is removed, but tokens containing digits are never removed
* optional light stemming for purely alphabetic tokens (off by default)
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from shopsearch.models import Product
from shopsearch.text.normalize import normalize_text

_TOKEN = re.compile(r"[^\W_]+(?:[.\-'][^\W_]+)*")
_SKU_TOKEN = re.compile(r"^[a-z]{3}-[a-z]{3}-\d{5}$")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have",
        "i", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our", "so", "than",
        "that", "the", "their", "them", "then", "there", "these", "this", "those", "to", "up",
        "us", "was", "we", "were", "what", "when", "which", "while", "who", "will", "with",
        "without", "you", "your",
    }
)  # fmt: skip


def _has_digit(token: str) -> bool:
    return any(ch.isdigit() for ch in token)


def light_stem(token: str) -> str:
    """Tiny suffix stripper for alphabetic tokens (no external dependency)."""
    if not token.isalpha() or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "sses", "xes", "zes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    return token


def _expand(raw: str) -> list[str]:
    token = raw.replace("'s", "").strip(".'")
    if not token:
        return []
    if "-" not in token:
        return [token]
    parts = [p for p in token.split("-") if p]
    if _SKU_TOKEN.match(token):
        return [token, *parts]
    if _has_digit(token):
        return [token, *parts, "".join(parts)]
    return [token, *parts]


def tokenize(text: str, *, stemming: bool = False) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN.findall(normalize_text(text)):
        for token in _expand(raw):
            if token in STOPWORDS and not _has_digit(token):
                continue
            tokens.append(light_stem(token) if stemming else token)
    return tokens


def product_text_fields(product: Product) -> dict[str, str]:
    """The catalog text BM25 indexes, by field (boosts are applied by the BM25 retriever)."""
    attribute_values = " ".join(
        str(v) for v in product.attributes.values() if not isinstance(v, bool)
    )
    return {
        "title": product.title,
        "brand": product.brand,
        "sku": product.sku,  # BRD-CAT-12345 -> whole + parts, so near-miss SKUs find siblings
        "category": f"{product.category} {product.subcategory}",
        "attributes": attribute_values,
        "tags": " ".join(product.tags),
        "description": product.description,
    }


def product_tokens(product: Product, *, stemming: bool = False) -> set[str]:
    return set(tokenize(" ".join(product_text_fields(product).values()), stemming=stemming))


def unique(tokens: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(tokens))
