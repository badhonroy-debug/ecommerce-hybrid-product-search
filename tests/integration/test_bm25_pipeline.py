"""generate (200 products) -> index -> search through the CLI and service, on disk, offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shopsearch import cli, service
from shopsearch.config import load_settings
from shopsearch.data.loader import load_catalog
from shopsearch.errors import IndexMismatchError, IndexMissingError, UnknownBrandError
from shopsearch.models import SearchMode
from shopsearch.retrieval.filters import product_matches
from tests.conftest import HANDWRITTEN_PATH

runner = CliRunner()


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_cache: Path) -> Path:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(model_cache))
    monkeypatch.setenv("CATALOG_PATH", str(tmp_path / "data" / "catalog.jsonl"))
    monkeypatch.setenv("GOLDEN_PATH", str(tmp_path / "data" / "golden.jsonl"))
    monkeypatch.setenv("GOLDEN_HANDWRITTEN_PATH", str(HANDWRITTEN_PATH))
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "indexes"))
    assert runner.invoke(cli.app, ["generate", "--size", "200", "--seed", "42"]).exit_code == 0
    return tmp_path


def test_search_before_index_is_a_friendly_error(env: Path) -> None:
    result = runner.invoke(cli.app, ["search", "mouse", "--mode", "bm25"])
    assert isinstance(result.exception, IndexMissingError)
    assert result.exception.hint == "run `uv run shopsearch index`"


def test_index_then_search_json(env: Path) -> None:
    first = runner.invoke(cli.app, ["index"])
    assert first.exit_code == 0, first.output
    assert "Indexed 200 products" in first.output
    assert "up to date" in runner.invoke(cli.app, ["index"]).output
    assert "Indexed 200" in runner.invoke(cli.app, ["index", "--rebuild"]).output

    result = runner.invoke(
        cli.app, ["search", "speaker", "--mode", "bm25", "--top-k", "3", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == "bm25"
    assert len(payload["hits"]) == 3
    assert payload["hits"][0]["bm25_rank"] == 1


def test_table_output_explain_and_no_results(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    table = runner.invoke(
        cli.app, ["search", "wireless", "--mode", "bm25", "--explain", "--top-k", "2"]
    )
    assert table.exit_code == 0
    assert "bm25 rank" in table.output
    empty = runner.invoke(cli.app, ["search", "zzzzqqq", "--mode", "bm25"])
    assert empty.exit_code == 0
    assert "No results" in empty.output


def test_catalog_change_requires_rebuild(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    runner.invoke(cli.app, ["generate", "--size", "200", "--seed", "43"])
    result = runner.invoke(cli.app, ["search", "mouse", "--mode", "bm25"])
    assert isinstance(result.exception, IndexMismatchError)
    assert result.exception.hint is not None
    assert "--rebuild" in result.exception.hint


def test_unknown_brand_filter_error(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    result = runner.invoke(cli.app, ["search", "mouse", "--mode", "bm25", "--brand", "Nordwav"])
    assert isinstance(result.exception, UnknownBrandError)


def test_every_filter_respected_on_real_index(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    settings = load_settings(_env_file=None)
    svc = service.open_search_service(settings)
    products = {p.product_id: p for p in load_catalog(settings.catalog_path)}
    brand = next(iter(products.values())).brand
    for kwargs in (
        {"brand": brand},
        {"category": "electronics"},
        {"min_price": 50.0},
        {"max_price": 40.0},
        {"in_stock": True},
        {"min_rating": 4.5},
        {"brand": brand, "max_price": 200.0, "in_stock": True},
    ):
        request = service.build_request(
            "wireless black size", mode=SearchMode.BM25, top_k=50, **kwargs
        )
        result = svc.search(request)
        for hit in result.hits:
            assert product_matches(products[hit.product_id], request.filters), (kwargs, hit)
