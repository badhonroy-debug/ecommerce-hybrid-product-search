"""Search filters: validation against the catalog vocabulary, and the product predicate.

The same predicate is used for BM25 masking and golden-label generation. The Qdrant filter
builder is added in phase 4.
"""

from __future__ import annotations

from collections.abc import Iterable

from rapidfuzz import fuzz, process

from shopsearch.errors import UnknownBrandError, UnknownCategoryError
from shopsearch.models import Product, SearchFilters

SUGGESTION_LIMIT = 3
SUGGESTION_CUTOFF = 60


def _suggest(value: str, choices: list[str]) -> list[str]:
    found = process.extract(
        value.lower(),
        [c.lower() for c in choices],
        scorer=fuzz.WRatio,
        limit=SUGGESTION_LIMIT,
        score_cutoff=SUGGESTION_CUTOFF,
    )
    return [choices[index] for _, _, index in found]


def validate_filters(
    filters: SearchFilters, brands: Iterable[str], categories: Iterable[str]
) -> SearchFilters:
    """Return filters with brand/category in catalog spelling; unknown values raise.

    Unknown brand/category errors carry the closest catalog values as suggestions.

    Numeric ranges (min <= max, prices >= 0, rating 1-5) are enforced by the SearchFilters model.
    """
    updates: dict[str, str] = {}
    for name, values, error in (
        ("brand", sorted(set(brands)), UnknownBrandError),
        ("category", sorted(set(categories)), UnknownCategoryError),
    ):
        value: str | None = getattr(filters, name)
        if value is None:
            continue
        canonical = {v.casefold(): v for v in values}
        if value.casefold() in canonical:
            updates[name] = canonical[value.casefold()]
            continue
        suggestions = _suggest(value, values)
        raise error(
            f"Unknown {name} {value!r}.",
            hint=f"did you mean: {', '.join(suggestions)}?" if suggestions else None,
            details={"suggestions": suggestions},
        )
    return filters.model_copy(update=updates) if updates else filters


def product_matches(product: Product, filters: SearchFilters) -> bool:
    if filters.brand is not None and product.brand.casefold() != filters.brand.casefold():
        return False
    if filters.category is not None and product.category.casefold() != filters.category.casefold():
        return False
    if filters.min_price is not None and product.price < filters.min_price:
        return False
    if filters.max_price is not None and product.price > filters.max_price:
        return False
    if filters.in_stock is not None and product.in_stock != filters.in_stock:
        return False
    return filters.min_rating is None or product.rating >= filters.min_rating
