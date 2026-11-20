from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from shopsearch.data.loader import load_catalog, load_golden, write_jsonl
from shopsearch.errors import (
    CatalogEmptyError,
    CatalogNotFoundError,
    CatalogValidationError,
    GoldenValidationError,
)
from shopsearch.models import Product


def _row(pid: str, sku: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "product_id": pid,
        "sku": sku,
        "title": "Kelvra MX-400 Mouse",
        "brand": "Kelvra",
        "category": "computer accessories",
        "subcategory": "mice",
        "price": 19.99,
        "currency": "USD",
        "rating": 4.0,
        "review_count": 3,
        "in_stock": True,
        "attributes": {"model": "MX-400"},
        "description": "A mouse. It works.",
        "tags": ["mice"],
    }
    row.update(overrides)
    return row


def _write(path: Path, rows: list[Any]) -> Path:
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_round_trip(tmp_path: Path) -> None:
    products = [Product(**_row("P1", "KLV-CMP-10001")), Product(**_row("P2", "KLV-CMP-10002"))]
    path = tmp_path / "catalog.jsonl"
    sha = write_jsonl(path, products)
    assert len(sha) == 64
    assert load_catalog(path) == products


def test_reports_every_problem_at_once(tmp_path: Path) -> None:
    rows: list[Any] = [
        _row("P1", "KLV-CMP-10001"),
        _row("P1", "KLV-CMP-10002"),  # duplicate id
        _row("P3", "KLV-CMP-10001"),  # duplicate sku
        _row("P4", "KLV-CMP-10004", price=0),  # invalid price
        _row("P5", "KLV-CMP-10005", rating=7),  # invalid rating
        {k: v for k, v in _row("P6", "KLV-CMP-10006").items() if k != "brand"},  # missing
        "{not json",
    ]
    path = _write(tmp_path / "catalog.jsonl", rows)
    with pytest.raises(CatalogValidationError) as info:
        load_catalog(path)
    message = info.value.message
    assert "6 problem(s)" in message
    assert "line 2: duplicate product_id 'P1' (first on line 1)" in message
    assert "line 3: duplicate sku 'KLV-CMP-10001' (first on line 1)" in message
    assert "line 4: price" in message
    assert "line 5: rating" in message
    assert "line 6: brand: Field required" in message
    assert "line 7: invalid JSON" in message
    assert info.value.code == "CATALOG_INVALID"
    assert len(info.value.details["errors"]) == 6  # type: ignore[arg-type]


def test_long_reports_are_truncated(tmp_path: Path) -> None:
    rows = [_row(f"P{i}", f"KLV-CMP-{10000 + i}", price=-1) for i in range(40)]
    path = _write(tmp_path / "catalog.jsonl", rows)
    with pytest.raises(CatalogValidationError, match=r"\.\.\. and 15 more"):
        load_catalog(path)


def test_missing_and_empty(tmp_path: Path) -> None:
    with pytest.raises(CatalogNotFoundError, match="shopsearch generate"):
        load_catalog(tmp_path / "nope.jsonl")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(CatalogEmptyError):
        load_catalog(empty)
    assert load_catalog(empty, allow_empty=True) == []


def _golden(qid: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "query_id": qid,
        "query": "kelvra mouse",
        "query_type": "brand_category",
        "filters": None,
        "relevant": {"P1": 2},
        "split": "dev",
    }
    row.update(overrides)
    return row


def test_golden_validation(tmp_path: Path) -> None:
    rows = [
        _golden("q1"),
        _golden("q1"),  # duplicate
        _golden("q2", relevant={"P9": 1}),  # unknown product
        _golden("q3", query_type="zero_result"),  # zero_result with labels
    ]
    path = _write(tmp_path / "golden.jsonl", rows)
    with pytest.raises(GoldenValidationError) as info:
        load_golden(path, product_ids={"P1"})
    message = info.value.message
    assert "line 2: duplicate query_id 'q1'" in message
    assert "line 3: unknown product ids ['P9']" in message
    assert "line 4" in message
    assert "no relevant products" in message


def test_golden_ok_without_id_check(tmp_path: Path) -> None:
    path = _write(tmp_path / "golden.jsonl", [_golden("q1", relevant={"P9": 2})])
    assert load_golden(path)[0].relevant == {"P9": 2}
    with pytest.raises(GoldenValidationError, match="not found"):
        load_golden(tmp_path / "missing.jsonl")
