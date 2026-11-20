from __future__ import annotations

import json
from collections.abc import Callable, Iterator

import pytest
from qdrant_client import QdrantClient

from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import CatalogEmptyError, IndexMismatchError, IndexMissingError
from shopsearch.indexing import (
    MANIFEST_FILE,
    IndexReport,
    build_index,
    check_dense_index,
    load_bm25_tokens,
)
from shopsearch.retrieval.bm25_retriever import CORPUS_FILE
from shopsearch.retrieval.dense_retriever import COLLECTION, collection_size
from tests.fakes import FakeEmbedder

PRODUCTS = generate_catalog(30, 1)


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    qdrant = QdrantClient(location=":memory:")
    yield qdrant
    qdrant.close()


@pytest.fixture
def build(
    client: QdrantClient,
) -> Callable[..., IndexReport]:
    def run(
        settings: Settings,
        sha: str = "sha-a",
        *,
        rebuild: bool = False,
        embedder: FakeEmbedder | None = None,
    ) -> IndexReport:
        return build_index(
            settings,
            PRODUCTS,
            sha,
            embedder=embedder or FakeEmbedder(dim=settings.embedding_dim),
            client=client,
            rebuild=rebuild,
        )

    return run


def test_build_writes_both_parts_and_manifest(
    make_settings: Callable[..., Settings], build: Callable[..., IndexReport], client: QdrantClient
) -> None:
    settings = make_settings()
    report = build(settings)
    assert report.bm25.built
    assert report.dense.built
    assert report.bm25.reason == report.dense.reason == "no index yet"
    manifest = json.loads((settings.index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["catalog_sha256"] == "sha-a"
    assert manifest["bm25"]["title_boost"] == 2
    assert manifest["dense"]["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert manifest["dense"]["embedding_dim"] == 384
    assert manifest["info"]["embed_query_prefix"].startswith("Represent this sentence")
    assert (settings.index_dir / CORPUS_FILE).is_file()
    assert collection_size(client) == 30
    assert len(load_bm25_tokens(settings, PRODUCTS, "sha-a")) == 30
    check_dense_index(settings, client, PRODUCTS, "sha-a")


def test_unchanged_catalog_skips_both_parts_unless_rebuild(
    make_settings: Callable[..., Settings], build: Callable[..., IndexReport]
) -> None:
    settings = make_settings()
    build(settings)
    embedder = FakeEmbedder(dim=384)
    skipped = build(settings, embedder=embedder)
    assert not skipped.built
    assert embedder.document_calls == 0  # no re-embedding when nothing changed
    forced = build(settings, rebuild=True, embedder=embedder)
    assert forced.bm25.reason == forced.dense.reason == "--rebuild"
    assert embedder.document_calls == 1


def test_parts_rebuild_independently(
    make_settings: Callable[..., Settings], build: Callable[..., IndexReport]
) -> None:
    build(make_settings())
    embedder = FakeEmbedder(dim=384)
    stemmed = build(make_settings(bm25_stemming=True), embedder=embedder)
    assert stemmed.bm25.built
    assert not stemmed.dense.built
    assert "stemming: False -> True" in stemmed.bm25.reason
    assert embedder.document_calls == 0

    other_model = make_settings(bm25_stemming=True, embedding_model="BAAI/bge-base-en-v1.5")
    report = build(other_model, embedder=embedder)
    assert report.dense.built
    assert not report.bm25.built
    assert "embedding_model" in report.dense.reason


def test_catalog_change_rebuilds_both(
    make_settings: Callable[..., Settings], build: Callable[..., IndexReport]
) -> None:
    settings = make_settings()
    build(settings)
    report = build(settings, "sha-b")
    assert report.bm25.reason == report.dense.reason == "catalog changed"


def test_document_format_change_triggers_rebuild(
    make_settings: Callable[..., Settings],
    build: Callable[..., IndexReport],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = make_settings()
    build(settings)
    monkeypatch.setattr("shopsearch.indexing.DOCUMENT_VERSION", 999)
    report = build(settings)
    assert report.bm25.built
    assert "document_version" in report.bm25.reason
    assert not report.dense.built


def test_dense_rebuilds_if_collection_vanished(
    make_settings: Callable[..., Settings], build: Callable[..., IndexReport], client: QdrantClient
) -> None:
    settings = make_settings()
    build(settings)
    client.delete_collection(COLLECTION)
    report = build(settings)
    assert report.dense.reason == "Qdrant collection missing or incomplete"
    assert collection_size(client) == 30


def test_k1_b_and_prefix_changes_do_not_require_rebuild(
    make_settings: Callable[..., Settings], build: Callable[..., IndexReport], client: QdrantClient
) -> None:
    build(make_settings())
    changed = make_settings(bm25_k1=0.9, bm25_b=0.3, embed_query_prefix="")
    assert len(load_bm25_tokens(changed, PRODUCTS, "sha-a")) == 30
    check_dense_index(changed, client, PRODUCTS, "sha-a")


def test_missing_index_and_mismatches(
    make_settings: Callable[..., Settings], build: Callable[..., IndexReport], client: QdrantClient
) -> None:
    settings = make_settings()
    with pytest.raises(IndexMissingError, match="No search index"):
        load_bm25_tokens(settings, PRODUCTS, "sha-a")
    with pytest.raises(IndexMissingError):
        check_dense_index(settings, client, PRODUCTS, "sha-a")
    build(settings)
    with pytest.raises(IndexMismatchError, match="catalog changed"):
        load_bm25_tokens(settings, PRODUCTS, "sha-OTHER")
    with pytest.raises(IndexMismatchError, match="bm25 settings changed"):
        load_bm25_tokens(make_settings(bm25_title_boost=1), PRODUCTS, "sha-a")
    with pytest.raises(IndexMismatchError, match="dense settings changed") as info:
        check_dense_index(make_settings(embedding_dim=768), client, PRODUCTS, "sha-a")
    assert info.value.hint is not None
    assert "--rebuild" in info.value.hint
    with pytest.raises(IndexMismatchError, match="does not match"):
        load_bm25_tokens(settings, PRODUCTS[:10], "sha-a")
    with pytest.raises(IndexMismatchError, match="has 30 points"):
        check_dense_index(settings, client, PRODUCTS[:10], "sha-a")


def test_corrupt_manifest(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    settings.index_dir.mkdir(parents=True)
    (settings.index_dir / MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="corrupt"):
        load_bm25_tokens(settings, PRODUCTS, "sha-a")


def test_empty_catalog_cannot_be_indexed(
    make_settings: Callable[..., Settings], client: QdrantClient
) -> None:
    with pytest.raises(CatalogEmptyError):
        build_index(make_settings(), [], "sha", embedder=FakeEmbedder(dim=384), client=client)
