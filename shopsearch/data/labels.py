"""Label rules: turn structured relevance rules into {product_id: grade} labels.

A rule is ``{"grade": 1|2, "where": {...}}``. ``where`` keys are Product fields (brand, category,
subcategory, in_stock, price, rating) or ``attributes.<name>``, optionally suffixed with
``__gte`` / ``__lte`` for numeric comparison. A scalar value means equality, a list means
"any of". A product's grade is the highest grade of any rule it matches; products that fail
the query's request filters are never relevant (the search could not return them).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from shopsearch.models import AttributeValue, Product, SearchFilters
from shopsearch.retrieval.filters import product_matches

RuleValue = AttributeValue | list[AttributeValue]
_PRODUCT_FIELDS = frozenset({"brand", "category", "subcategory", "in_stock", "price", "rating"})
_OPS = frozenset({"eq", "gte", "lte"})


class LabelRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    grade: Literal[1, 2]
    where: dict[str, RuleValue]

    @field_validator("where")
    @classmethod
    def _known_keys(cls, where: dict[str, RuleValue]) -> dict[str, RuleValue]:
        if not where:
            raise ValueError("'where' must not be empty")
        for key, value in where.items():
            field, op = _split(key)
            if op not in _OPS:
                raise ValueError(f"unknown operator in {key!r}")
            if not (field in _PRODUCT_FIELDS or field.startswith("attributes.")):
                raise ValueError(f"unknown field {field!r}")
            if op != "eq" and not isinstance(value, int | float):
                raise ValueError(f"{key!r} needs a number")
        return where


def _split(key: str) -> tuple[str, str]:
    field, sep, op = key.partition("__")
    return field, (op if sep else "eq")


def _value_of(product: Product, field: str) -> AttributeValue | None:
    if field.startswith("attributes."):
        return product.attributes.get(field.removeprefix("attributes."))
    value: AttributeValue = getattr(product, field)
    return value


def _same(actual: AttributeValue, expected: AttributeValue) -> bool:
    """Strict equality: bools only match bools, strings only strings (YAML `32` != "32")."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, str) or isinstance(expected, str):
        return isinstance(actual, str) and isinstance(expected, str) and actual == expected
    return actual == expected  # int / float


def rule_matches(product: Product, where: Mapping[str, RuleValue]) -> bool:
    for key, expected in where.items():
        field, op = _split(key)
        actual = _value_of(product, field)
        if actual is None:
            return False
        if op == "eq":
            options = expected if isinstance(expected, list) else [expected]
            if not any(_same(actual, option) for option in options):
                return False
        else:
            if isinstance(actual, bool) or not isinstance(actual, int | float):
                return False
            if isinstance(expected, bool) or not isinstance(expected, int | float):
                return False
            if op == "gte" and not actual >= expected:
                return False
            if op == "lte" and not actual <= expected:
                return False
    return True


def materialize(
    products: Sequence[Product], rules: Sequence[LabelRule], filters: SearchFilters | None
) -> dict[str, Literal[1, 2]]:
    labels: dict[str, Literal[1, 2]] = {}
    for product in products:
        if filters is not None and not product_matches(product, filters):
            continue
        grades = [rule.grade for rule in rules if rule_matches(product, rule.where)]
        if grades:
            labels[product.product_id] = 2 if 2 in grades else 1
    return labels
