from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import pytest
from qdrant_client import QdrantClient

from shopsearch import service
from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import ModeNotAvailableError
from shopsearch.factory import build_search_service
from shopsearch.indexing import tokenization_config
from shopsearch.interfaces import Candidate, Vector
from shopsearch.models import MatchType, SearchFilters, SearchMode
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    dense_document_text,
    write_collection,
)
from shopsearch.retrieval.embedder import CachedEmbedder
from shopsearch.service import SearchService
from tests.fakes import FakeEmbedder

PRODUCTS = generate_catalog(200, 42)


@pytest.fixture
def parts(make_settings: Callable[..., Settings]) -> Iterator[tuple[SearchService, FakeEmbedder]]:
    settings = make_settings(embedding_dim=64)
    inner = FakeEmbedder(dim=64)
    client = QdrantClient(location=":memory:")
    write_collection(
        client, PRODUCTS, inner.embed_documents([dense_document_text(p) for p in PRODUCTS]), 64
    )
    inner.document_calls = 0
    config = tokenization_config(settings)
    svc = build_search_service(
        settings,
        PRODUCTS,
        [document_tokens(p, config) for p in PRODUCTS],
        embedder=CachedEmbedder(inner),
        dense=QdrantDenseRetriever(client),
    )
    with svc:
        yield svc, inner


def _dense(query: str, **kw: object) -> object:
    return service.build_request(query, mode=SearchMode.DENSE, **kw)  # type: ignore[arg-type]


def test_dense_search_ranks_and_latency(parts: tuple[SearchService, FakeEmbedder]) -> None:
    svc, inner = parts
    result = svc.search(_dense("speaker black", top_k=5, explain=True))  # type: ignore[arg-type]
    assert result.mode is SearchMode.DENSE
    assert [h.dense_rank for h in result.hits] == [1, 2, 3, 4, 5]
    assert all(h.bm25_rank is None for h in result.hits)
    assert all(h.explanation is not None and h.explanation.dense_rank for h in result.hits)
    assert result.stage_latency_ms.embed > 0
    assert result.stage_latency_ms.dense > 0
    assert result.stage_latency_ms.bm25 == 0
    assert inner.query_calls == 1  # (prefix-once is tested on FastEmbedEmbedder itself)


def test_repeated_query_uses_the_lru_cache(parts: tuple[SearchService, FakeEmbedder]) -> None:
    svc, inner = parts
    svc.search(_dense("couch"))  # type: ignore[arg-type]
    svc.search(_dense("couch", top_k=3))  # type: ignore[arg-type]
    assert inner.query_calls == 1


def test_exact_sku_and_stopword_queries_never_embed(
    parts: tuple[SearchService, FakeEmbedder],
) -> None:
    svc, inner = parts
    sku_result = svc.search(_dense(PRODUCTS[5].sku))  # type: ignore[arg-type]
    assert sku_result.match_type is MatchType.EXACT_SKU
    stop_result = svc.search(_dense("the and of"))  # type: ignore[arg-type]
    assert stop_result.hits == []
    assert inner.query_calls == 0


def test_dense_filters(parts: tuple[SearchService, FakeEmbedder]) -> None:
    svc, _ = parts
    result = svc.search(_dense("speaker", in_stock=False, max_price=100, top_k=50))  # type: ignore[arg-type]
    assert result.hits
    by_id = {p.product_id: p for p in PRODUCTS}
    assert all(not by_id[h.product_id].in_stock for h in result.hits)
    assert all(by_id[h.product_id].price <= 100 for h in result.hits)


def test_dense_mode_needs_dense_components(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    config = tokenization_config(settings)
    bm25_only = build_search_service(
        settings, PRODUCTS, [document_tokens(p, config) for p in PRODUCTS]
    )
    with pytest.raises(ModeNotAvailableError, match="dense index"):
        bm25_only.search(_dense("couch"))  # type: ignore[arg-type]
    with pytest.raises(ModeNotAvailableError, match="phase 5"):
        bm25_only.search(service.build_request("couch", mode=SearchMode.HYBRID))


class ClosingDense:
    def __init__(self) -> None:
        self.closed = 0

    def retrieve(self, query_vector: Vector, filters: SearchFilters, limit: int) -> list[Candidate]:
        return []

    def close(self) -> None:
        self.closed += 1


def test_close_releases_components(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    dense = ClosingDense()
    config = tokenization_config(settings)
    tokens: Sequence[Sequence[str]] = [document_tokens(p, config) for p in PRODUCTS]
    with build_search_service(settings, PRODUCTS, tokens, embedder=FakeEmbedder(), dense=dense):
        pass
    assert dense.closed == 1
