"""The committed data/ files must load cleanly and equal a fresh default regeneration."""

from __future__ import annotations

from collections.abc import Callable

from shopsearch import service
from shopsearch.config import Settings
from shopsearch.data.loader import load_catalog, load_golden
from tests.conftest import DEFAULT_SEED, DEFAULT_SIZE, REPO_ROOT

COMMITTED_CATALOG = REPO_ROOT / "data" / "catalog.jsonl"
COMMITTED_GOLDEN = REPO_ROOT / "data" / "golden_queries.jsonl"


def test_committed_files_load_and_validate() -> None:
    products = load_catalog(COMMITTED_CATALOG)
    assert len(products) == DEFAULT_SIZE
    queries = load_golden(COMMITTED_GOLDEN, product_ids={p.product_id for p in products})
    assert len(queries) >= 80


def test_committed_files_match_regeneration(make_settings: Callable[..., Settings]) -> None:
    report = service.generate_data(make_settings(), size=DEFAULT_SIZE, seed=DEFAULT_SEED)
    assert report.catalog_path.read_bytes() == COMMITTED_CATALOG.read_bytes()
    assert report.golden_path.read_bytes() == COMMITTED_GOLDEN.read_bytes()
    assert report.skipped_queries == []
