"""Price/stock constraints read from the query text (D-027)."""

from __future__ import annotations

import pytest

from shopsearch.text.query_analyzer import QueryAnalyzer
from shopsearch.text.query_filters import extract_query_filters


@pytest.mark.parametrize(
    ("query", "rest", "min_price", "max_price", "in_stock"),
    [
        ("wireless keyboard under 50", "wireless keyboard", None, 50.0, None),
        ("wireless keyboard under $50 with backlight", "wireless keyboard with backlight",
         None, 50.0, None),
        ("headphones below 99.99 dollars", "headphones", None, 99.99, None),
        ("mouse less than $30", "mouse", None, 30.0, None),
        ("cheaper than 40 usd socks", "socks", None, 40.0, None),
        ("monitor up to $400", "monitor", None, 400.0, None),
        ("running shoes over 100", "running shoes", 100.0, None, None),
        ("office chair more than $500", "office chair", 500.0, None, None),
        ("yoga mat $20-$40", "yoga mat", 20.0, 40.0, None),
        ("yoga mat $20 to $40", "yoga mat", 20.0, 40.0, None),
        ("headphones between 50 and 100", "headphones", 50.0, 100.0, None),
        ("desk in stock under 300", "desk", None, 300.0, True),
        ("blender available now", "blender", None, None, True),
        ("standing desk under $400 in-stock", "standing desk", None, 400.0, True),
    ],
)  # fmt: skip
def test_constraints_are_extracted(
    query: str, rest: str, min_price: float | None, max_price: float | None, in_stock: bool | None
) -> None:
    remaining, found = extract_query_filters(query)
    assert remaining == rest
    assert (found.min_price, found.max_price, found.in_stock) == (min_price, max_price, in_stock)
    assert found.phrases


@pytest.mark.parametrize(
    "query",
    [
        "teal 20 oz travel mug",  # a size, not a price
        "water bottle under 40 oz",  # unit after the number
        "at least 4 stars mouse",
        "sofa over 2 seats",
        "24 inch 4k monitor",
        "backpack 20-30 liters",  # a range without currency or "between"
        "between 2 and 4 seats sofa",
        "over-ear headphones",
        "nordwave rx-210 webcam",
    ],
)
def test_numbers_that_are_not_prices_are_left_alone(query: str) -> None:
    remaining, found = extract_query_filters(query)
    assert found.is_empty()
    assert remaining == query


def test_contradictory_prices_are_ignored() -> None:
    _, found = extract_query_filters("over $100 under $50 headphones")
    assert found.min_price is None
    assert found.max_price is None


def test_analyzer_uses_the_text_without_the_phrase() -> None:
    analyzer = QueryAnalyzer(["Nordwave"], max_chars=200, fuzzy_threshold=85, parse_filters=True)
    analysis = analyzer.analyze("wireless keyboard under $50")
    assert analysis.text == "wireless keyboard"
    assert analysis.bm25_tokens == ["wireless", "keyboard"]
    assert analysis.query_filters is not None
    assert analysis.query_filters.max_price == 50.0
    assert analysis.cleaned == "wireless keyboard under $50"  # the original is kept


def test_analyzer_off_by_setting_and_never_for_skus() -> None:
    off = QueryAnalyzer([], max_chars=200, fuzzy_threshold=85, parse_filters=False)
    assert off.analyze("keyboard under 50").query_filters is None
    on = QueryAnalyzer([], max_chars=200, fuzzy_threshold=85, parse_filters=True)
    assert on.analyze("NRD-ELE-97826").query_filters is None


def test_has_digits_marks_identifier_like_queries() -> None:
    analyzer = QueryAnalyzer([], max_chars=200, fuzzy_threshold=85, parse_filters=True)
    assert analyzer.analyze("tr675 smartwatches").has_digits
    assert analyzer.analyze("24 inch 4k monitor").has_digits
    assert not analyzer.analyze("couch").has_digits
    # the price phrase is removed first, so a price alone does not block expansion
    assert not analyzer.analyze("comfortable mouse under $40").has_digits
