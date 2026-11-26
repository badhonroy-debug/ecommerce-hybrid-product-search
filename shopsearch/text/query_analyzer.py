"""Cheap query analysis before any retrieval or model call (SPEC §7).

* validation: strip control characters, collapse whitespace, reject empty / too long /
  punctuation-only queries with specific errors
* exact-SKU detection: the whole query looks like BRD-CAT-12345 (case-insensitive)
* fuzzy brand correction: a query token that is not a known catalog term but is within
  FUZZY_BRAND_THRESHOLD (rapidfuzz ratio, 0-100) of a brand adds that brand's token to the BM25
  query; the original token is kept, and the correction is reported
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from shopsearch.errors import EmptyQueryError, PunctuationOnlyQueryError, QueryTooLongError
from shopsearch.models import SKU_PATTERN
from shopsearch.text.query_filters import QueryFilters, extract_query_filters
from shopsearch.text.tokenizer import tokenize, unique

_SPACES = re.compile(r"\s+")
MIN_FUZZY_TOKEN_LENGTH = 4


def clean_query(text: str, max_chars: int) -> str:
    """Return the cleaned query or raise a specific user error."""
    no_controls = "".join(
        " " if unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") else ch for ch in text
    )
    cleaned = _SPACES.sub(" ", no_controls).strip()
    if not cleaned:
        raise EmptyQueryError("Query is empty.", hint="type something to search for")
    if len(cleaned) > max_chars:
        raise QueryTooLongError(
            f"Query is {len(cleaned)} characters; the limit is {max_chars}.",
            hint="shorten the query",
            details={"length": len(cleaned), "max": max_chars},
        )
    if not any(ch.isalnum() for ch in cleaned):
        raise PunctuationOnlyQueryError(
            "Query has no letters or digits.", hint="search for a product, brand or SKU"
        )
    return cleaned


@dataclass(frozen=True)
class BrandCorrection:
    original: str
    brand: str
    score: float


@dataclass(frozen=True)
class QueryAnalysis:
    raw: str
    cleaned: str
    sku: str | None  # upper-cased SKU if the whole query matches the SKU pattern
    tokens: list[str]  # tokens of the cleaned query
    bm25_tokens: list[str]  # tokens + corrected brand tokens (deduplicated)
    brand_corrections: list[BrandCorrection] = field(default_factory=list)
    search_text: str | None = None  # cleaned text minus price/stock phrases (D-027)
    query_filters: QueryFilters | None = None  # constraints read from the query text

    @property
    def text(self) -> str:
        """What retrieval, embedding and reranking see."""
        return self.cleaned if self.search_text is None else self.search_text

    @property
    def has_digits(self) -> bool:
        """Identifier/attribute-like queries (model numbers, sizes): no LLM expansion (D-025)."""
        return any(ch.isdigit() for ch in self.text)

    @property
    def corrections(self) -> list[str]:
        return [f"showing results for {c.brand.lower()}" for c in self.brand_corrections]


class QueryAnalyzer:
    def __init__(
        self,
        brands: Iterable[str],
        *,
        max_chars: int,
        fuzzy_threshold: float,
        known_terms: Collection[str] = (),
        stemming: bool = False,
        parse_filters: bool = False,
    ) -> None:
        self._parse_filters = parse_filters
        self._brands = sorted(set(brands))
        self._brand_keys = [b.lower() for b in self._brands]
        self._max_chars = max_chars
        self._threshold = fuzzy_threshold
        self._known = known_terms
        self._stemming = stemming

    def _correct_brands(self, tokens: list[str]) -> list[BrandCorrection]:
        corrections: list[BrandCorrection] = []
        brand_set = set(self._brand_keys)
        for token in tokens:
            if (
                len(token) < MIN_FUZZY_TOKEN_LENGTH
                or not token.isalpha()
                or token in brand_set
                or token in self._known
            ):
                continue
            match = process.extractOne(
                token, self._brand_keys, scorer=fuzz.ratio, score_cutoff=self._threshold
            )
            if match is not None:
                _, score, index = match
                corrections.append(BrandCorrection(token, self._brands[index], float(score)))
        return corrections

    def bm25_tokens_for(self, text: str) -> list[str]:
        """BM25 query tokens for an extra query text (an expansion paraphrase)."""
        return unique(tokenize(text, stemming=self._stemming))

    def analyze(self, text: str) -> QueryAnalysis:
        cleaned = clean_query(text, self._max_chars)
        upper = cleaned.upper()
        sku = upper if SKU_PATTERN.match(upper) else None
        search_text: str | None = None
        query_filters: QueryFilters | None = None
        if self._parse_filters and sku is None:
            remaining, found = extract_query_filters(cleaned)
            if not found.is_empty():
                search_text, query_filters = remaining, found
        base = cleaned if search_text is None else search_text
        tokens = tokenize(base)  # unstemmed: fuzzy matching works on surface forms
        corrections = self._correct_brands(tokens)
        extra = [t for c in corrections for t in tokenize(c.brand)]
        bm25_tokens = (
            tokenize(" ".join([base, *extra]), stemming=True)
            if self._stemming
            else unique([*tokens, *extra])
        )
        return QueryAnalysis(
            text, cleaned, sku, tokens, unique(bm25_tokens), corrections, search_text,
            query_filters,
        )  # fmt: skip
