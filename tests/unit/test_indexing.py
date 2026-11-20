from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import CatalogEmptyError, IndexMismatchError, IndexMissingError
from shopsearch.indexing import MANIFEST_FILE, build_index, load_bm25_tokens
from shopsearch.retrieval.bm25_retriever import CORPUS_FILE

PRODUCTS = generate_catalog(30, 1)


def test_build_writes_corpus_and_manifest(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    report = build_index(settings, PRODUCTS, "sha-a")
    assert report.built
    assert report.reason == "no index yet"
    assert report.products == 30
    manifest = json.loads((settings.index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["catalog_sha256"] == "sha-a"
    assert manifest["bm25"] == {"title_boost": 2, "brand_boost": 2, "stemming": False}
    assert (settings.index_dir / CORPUS_FILE).is_file()
    assert len(load_bm25_tokens(settings, PRODUCTS, "sha-a")) == 30


def test_unchanged_catalog_skips_unless_rebuild(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    build_index(settings, PRODUCTS, "sha-a")
    skipped = build_index(settings, PRODUCTS, "sha-a")
    assert not skipped.built
    assert skipped.vocabulary > 0
    forced = build_index(settings, PRODUCTS, "sha-a", rebuild=True)
    assert forced.built
    assert forced.reason == "--rebuild"


def test_catalog_or_settings_change_triggers_rebuild(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings()
    build_index(settings, PRODUCTS, "sha-a")
    assert build_index(settings, PRODUCTS, "sha-b").reason == "catalog changed"
    stemmed = make_settings(bm25_stemming=True)
    assert "tokenization settings changed" in build_index(stemmed, PRODUCTS, "sha-b").reason


def test_document_format_change_triggers_rebuild(
    make_settings: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings()
    build_index(settings, PRODUCTS, "sha-a")
    monkeypatch.setattr("shopsearch.indexing.DOCUMENT_VERSION", 999)
    assert build_index(settings, PRODUCTS, "sha-a").reason == (
        "BM25 document format changed (code update)"
    )


def test_k1_b_changes_do_not_require_rebuild(make_settings: Callable[..., Settings]) -> None:
    build_index(make_settings(), PRODUCTS, "sha-a")
    assert len(load_bm25_tokens(make_settings(bm25_k1=0.9, bm25_b=0.3), PRODUCTS, "sha-a")) == 30


def test_missing_index_and_mismatches(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    with pytest.raises(IndexMissingError, match="No search index"):
        load_bm25_tokens(settings, PRODUCTS, "sha-a")
    build_index(settings, PRODUCTS, "sha-a")
    with pytest.raises(IndexMismatchError, match="catalog changed"):
        load_bm25_tokens(settings, PRODUCTS, "sha-OTHER")
    with pytest.raises(IndexMismatchError, match="tokenization settings changed"):
        load_bm25_tokens(make_settings(bm25_title_boost=1), PRODUCTS, "sha-a")
    with pytest.raises(IndexMismatchError) as info:
        load_bm25_tokens(settings, PRODUCTS[:10], "sha-a")
    assert info.value.hint is not None
    assert "--rebuild" in info.value.hint


def test_corrupt_manifest(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    settings.index_dir.mkdir(parents=True)
    (settings.index_dir / MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="corrupt"):
        load_bm25_tokens(settings, PRODUCTS, "sha-a")


def test_empty_catalog_cannot_be_indexed(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(CatalogEmptyError):
        build_index(make_settings(), [], "sha")
