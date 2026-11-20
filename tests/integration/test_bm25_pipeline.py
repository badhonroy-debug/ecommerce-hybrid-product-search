"""generate (200 products) -> index (FakeEmbedder, on-disk local Qdrant) -> search via CLI/service.

Offline: the autouse fixture in conftest.py swaps factory.build_embedder for FakeEmbedder.
"""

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
    monkeypatch.setenv("COLUMNS", "200")  # keep Rich table headers on one line
    assert runner.invoke(cli.app, ["generate", "--size", "200", "--seed", "42"]).exit_code == 0
    return tmp_path


def test_search_before_index_is_a_friendly_error(env: Path) -> None:
    result = runner.invoke(cli.app, ["search", "mouse", "--mode", "bm25"])
    assert isinstance(result.exception, IndexMissingError)
    assert result.exception.hint == "run `uv run shopsearch index`"


def test_index_builds_both_parts_then_skips(env: Path) -> None:
    first = runner.invoke(cli.app, ["index"])
    assert first.exit_code == 0, first.output
    assert "Index for 200 products" in first.output
    assert "bm25  built" in first.output
    assert "dense built" in first.output
    assert "200 vectors x 384 dims" in first.output
    assert (env / "indexes" / "qdrant").is_dir()
    second = runner.invoke(cli.app, ["index"])
    assert "Nothing to do" in second.output
    forced = runner.invoke(cli.app, ["index", "--rebuild"])
    assert forced.output.count("(--rebuild)") == 2


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_json_in_each_mode(env: Path, mode: str) -> None:
    runner.invoke(cli.app, ["index"])
    result = runner.invoke(cli.app, ["search", "speaker", "--mode", mode, "--top-k", "3", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == mode
    assert len(payload["hits"]) == 3
    rank_field = {"bm25": "bm25_rank", "dense": "dense_rank", "hybrid": "fused_rank"}[mode]
    assert [h[rank_field] for h in payload["hits"]] == [1, 2, 3]
    stages = payload["stage_latency_ms"]
    assert (stages["embed"] > 0) == (mode in ("dense", "hybrid"))
    assert (stages["bm25"] > 0) == (mode in ("bm25", "hybrid"))


def test_table_output_explain_and_no_results(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    table = runner.invoke(
        cli.app, ["search", "wireless", "--mode", "hybrid", "--explain", "--top-k", "2"]
    )
    assert table.exit_code == 0
    for column in ("bm25 rank", "dense rank", "bm25 contrib", "dense contrib", "fused rank"):
        assert column in table.output
    empty = runner.invoke(cli.app, ["search", "zzzzqqq", "--mode", "bm25"])
    assert empty.exit_code == 0
    assert "No results" in empty.output


def test_compare_command(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    result = runner.invoke(cli.app, ["compare", "speaker black", "--top-k", "3"])
    assert result.exit_code == 0, result.output
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        assert mode in result.output
    assert "bm25 #" in result.output  # hybrid cells show where each hit came from
    assert "fused #" in result.output  # reranked cells show their pre-rerank position
    assert result.output.count(" ms (") == 4  # one latency line per mode (all available now)
    assert "rerank " in result.output


def test_catalog_change_requires_rebuild(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    runner.invoke(cli.app, ["generate", "--size", "200", "--seed", "43"])
    result = runner.invoke(cli.app, ["search", "mouse", "--mode", "bm25"])
    assert isinstance(result.exception, IndexMismatchError)
    assert result.exception.hint is not None
    assert "--rebuild" in result.exception.hint


def test_embedding_model_change_requires_rebuild(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(cli.app, ["index"])
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    result = runner.invoke(cli.app, ["search", "mouse", "--mode", "dense"])
    assert isinstance(result.exception, IndexMismatchError)
    assert "embedding_model" in result.exception.message
    rebuilt = runner.invoke(cli.app, ["index"])
    assert "bm25  up to date" in rebuilt.output
    assert "dense built" in rebuilt.output


def test_unknown_brand_filter_error(env: Path) -> None:
    runner.invoke(cli.app, ["index"])
    result = runner.invoke(cli.app, ["search", "mouse", "--mode", "dense", "--brand", "Nordwav"])
    assert isinstance(result.exception, UnknownBrandError)


@pytest.mark.parametrize("mode", [SearchMode.BM25, SearchMode.DENSE, SearchMode.HYBRID])
def test_every_filter_respected_on_real_index(env: Path, mode: SearchMode) -> None:
    runner.invoke(cli.app, ["index"])
    settings = load_settings(_env_file=None)
    products = {p.product_id: p for p in load_catalog(settings.catalog_path)}
    brand = next(iter(products.values())).brand
    with service.open_search_service(settings) as svc:
        for kwargs in (
            {"brand": brand},
            {"category": "electronics"},
            {"min_price": 50.0},
            {"max_price": 40.0},
            {"in_stock": True},
            {"min_rating": 4.5},
            {"brand": brand, "max_price": 200.0, "in_stock": True},
        ):
            request = service.build_request("wireless black size", mode=mode, top_k=50, **kwargs)
            result = svc.search(request)
            assert result.hits or mode is SearchMode.BM25  # dense/hybrid always return something
            for hit in result.hits:
                assert product_matches(products[hit.product_id], request.filters), (kwargs, hit)
