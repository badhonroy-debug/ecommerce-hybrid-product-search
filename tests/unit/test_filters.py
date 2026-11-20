from __future__ import annotations

import pytest

from shopsearch.errors import UnknownBrandError, UnknownCategoryError
from shopsearch.models import SearchFilters
from shopsearch.retrieval.filters import validate_filters

BRANDS = ["Nordwave", "Kelvra", "Auralis"]
CATEGORIES = ["electronics", "home & kitchen", "furniture"]


def test_canonical_case_is_restored() -> None:
    filters = validate_filters(
        SearchFilters(brand="nordwave", category="HOME & KITCHEN"), BRANDS, CATEGORIES
    )
    assert (filters.brand, filters.category) == ("Nordwave", "home & kitchen")


def test_no_filters_pass_through_unchanged() -> None:
    filters = SearchFilters(min_price=5)
    assert validate_filters(filters, BRANDS, CATEGORIES) is filters


def test_unknown_brand_suggests_closest() -> None:
    with pytest.raises(UnknownBrandError) as info:
        validate_filters(SearchFilters(brand="Nordwav"), BRANDS, CATEGORIES)
    assert info.value.details["suggestions"] == ["Nordwave"]
    assert info.value.hint == "did you mean: Nordwave?"
    assert info.value.exit_code == 1


def test_unknown_category_suggests_closest() -> None:
    with pytest.raises(UnknownCategoryError) as info:
        validate_filters(SearchFilters(category="kitchen"), BRANDS, CATEGORIES)
    assert "home & kitchen" in info.value.details["suggestions"]  # type: ignore[operator]


def test_unknown_value_without_close_match_has_no_hint() -> None:
    with pytest.raises(UnknownBrandError) as info:
        validate_filters(SearchFilters(brand="zzzz"), BRANDS, CATEGORIES)
    assert info.value.hint is None
