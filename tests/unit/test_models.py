from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from shopsearch.models import (
    GoldenQuery,
    Product,
    QueryType,
    SearchFilters,
    SearchMode,
    SearchRequest,
)


def _product(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "product_id": "P0001",
        "sku": "NRD-ELE-10442",
        "title": "Nordwave MX-400 Wireless Mouse",
        "brand": "Nordwave",
        "category": "computer accessories",
        "subcategory": "mice",
        "price": 49.99,
        "currency": "USD",
        "rating": 4.4,
        "review_count": 120,
        "in_stock": True,
        "attributes": {"color": "black", "wireless": True, "dpi": 1600},
        "description": "A quiet mouse. Fits the hand well.",
        "tags": ["wireless", "ergonomic"],
    }
    data.update(overrides)
    return data


def test_valid_product() -> None:
    product = Product(**_product())
    assert product.sku == "NRD-ELE-10442"
    assert product.attributes["dpi"] == 1600


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("price", 0),
        ("price", -1.0),
        ("price", 9.999),
        ("rating", 0.9),
        ("rating", 5.1),
        ("sku", "nrd-ele-10442"),
        ("sku", "NRD-ELE-1044"),
        ("currency", "usd"),
        ("title", ""),
        ("review_count", -1),
    ],
)
def test_invalid_product_fields(field: str, value: object) -> None:
    with pytest.raises(ValidationError, match=field):
        Product(**_product(**{field: value}))


def test_missing_field_and_extra_field_rejected() -> None:
    data = _product()
    del data["brand"]
    with pytest.raises(ValidationError, match="brand"):
        Product(**data)
    with pytest.raises(ValidationError, match="unexpected"):
        Product(**_product(unexpected=1))


def test_product_is_immutable() -> None:
    product = Product(**_product())
    with pytest.raises(ValidationError):
        product.price = 1.0  # type: ignore[misc]


def test_filters_price_range() -> None:
    assert SearchFilters(min_price=10, max_price=10).min_price == 10
    with pytest.raises(ValidationError, match="min_price"):
        SearchFilters(min_price=50, max_price=10)
    with pytest.raises(ValidationError):
        SearchFilters(min_price=-1)
    with pytest.raises(ValidationError):
        SearchFilters(min_rating=6)
    with pytest.raises(ValidationError):
        SearchFilters(min_rating=0.5)


def test_filters_is_empty() -> None:
    assert SearchFilters().is_empty()
    assert not SearchFilters(in_stock=False).is_empty()


def test_search_request_defaults() -> None:
    request = SearchRequest(query="mouse")
    assert request.mode is SearchMode.HYBRID_RERANK
    assert request.filters.is_empty()
    assert request.top_k is None
    with pytest.raises(ValidationError):
        SearchRequest(query="mouse", top_k=0)


def test_golden_query_label_rules() -> None:
    ok = GoldenQuery(
        query_id="q1", query="mx400 mouse", query_type="partial_model",
        relevant={"P0001": 2, "P0002": 1}, split="dev",
    )  # fmt: skip
    assert ok.query_type is QueryType.PARTIAL_MODEL
    GoldenQuery(query_id="q2", query="hovercraft", query_type="zero_result", split="test")
    with pytest.raises(ValidationError, match="no relevant"):
        GoldenQuery(
            query_id="q3", query="x", query_type="zero_result", relevant={"P1": 2}, split="dev"
        )
    with pytest.raises(ValidationError, match="at least one relevant"):
        GoldenQuery(query_id="q4", query="x", query_type="semantic", split="dev")
    with pytest.raises(ValidationError, match="relevant"):
        GoldenQuery(
            query_id="q5", query="x", query_type="semantic", relevant={"P1": 3}, split="dev"
        )
    with pytest.raises(ValidationError, match="split"):
        GoldenQuery(query_id="q6", query="x", query_type="semantic", relevant={"P1": 2}, split="x")
