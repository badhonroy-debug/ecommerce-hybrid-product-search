from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from shopsearch.data.labels import LabelRule, materialize, rule_matches
from shopsearch.models import Product, SearchFilters


def _product(pid: str = "P1", **overrides: Any) -> Product:
    data: dict[str, Any] = {
        "product_id": pid,
        "sku": "NRD-ELE-10001",
        "title": "Nordwave MX-400 Wireless Mouse",
        "brand": "Nordwave",
        "category": "computer accessories",
        "subcategory": "mice",
        "price": 49.99,
        "currency": "USD",
        "rating": 4.2,
        "review_count": 10,
        "in_stock": True,
        "attributes": {"model": "MX-400", "wireless": True, "dpi": 1600, "size": "32"},
        "description": "A mouse. It clicks.",
        "tags": [],
    }
    data.update(overrides)
    return Product(**data)


def test_equality_list_and_attributes() -> None:
    p = _product()
    assert rule_matches(p, {"subcategory": "mice", "attributes.wireless": True})
    assert rule_matches(p, {"brand": ["Kelvra", "Nordwave"]})
    assert not rule_matches(p, {"brand": "Kelvra"})
    assert not rule_matches(p, {"attributes.missing": True})


def test_strict_types() -> None:
    p = _product()
    assert not rule_matches(p, {"attributes.wireless": 1})  # bool is not int
    assert not rule_matches(p, {"attributes.dpi": True})
    assert not rule_matches(p, {"attributes.size": 32})  # "32" is not 32
    assert rule_matches(p, {"attributes.size": "32"})
    assert rule_matches(p, {"attributes.dpi": 1600.0})  # int == float is fine


def test_numeric_comparisons() -> None:
    p = _product()
    assert rule_matches(p, {"attributes.dpi__gte": 1600, "price__lte": 50})
    assert not rule_matches(p, {"attributes.dpi__gte": 1601})
    assert not rule_matches(p, {"rating__gte": 4.5})
    assert not rule_matches(p, {"attributes.wireless__gte": 0})  # bools never compare


def test_materialize_takes_max_grade_and_respects_filters() -> None:
    a = _product("A")
    b = _product("B", sku="NRD-ELE-10002", price=80.0, attributes={"model": "MX-401"})
    c = _product("C", sku="NRD-ELE-10003", subcategory="keyboards", attributes={"model": "KB-100"})
    rules = [
        LabelRule(grade=1, where={"subcategory": "mice"}),
        LabelRule(grade=2, where={"attributes.model": "MX-400"}),
    ]
    assert materialize([a, b, c], rules, None) == {"A": 2, "B": 1}
    assert materialize([a, b, c], rules, SearchFilters(max_price=60)) == {"A": 2}


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ({}, "must not be empty"),
        ({"colour": "red"}, "unknown field"),
        ({"price__between": 3}, "unknown operator"),
        ({"price__gte": "cheap"}, "needs a number"),
    ],
)
def test_rule_validation(where: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        LabelRule(grade=2, where=where)
