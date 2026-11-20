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
from shopsearch.models import MatchType, RerankProvider, SearchFilters, SearchMode
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    dense_document_text,
    write_collection,
)
from shopsearch.retrieval.embedder import CachedEmbedder
from shopsearch.retrieval.rerankers import NoopReranker
from shopsearch.service import SearchService
from tests.fakes import FakeEmbedder, FakeReranker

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
        rerankers={RerankProvider.LOCAL: FakeReranker(), RerankProvider.NONE: NoopReranker()},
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
    with pytest.raises(ModeNotAvailableError, match="'hybrid' needs an embedder"):
        bm25_only.search(service.build_request("couch", mode=SearchMode.HYBRID))
    with pytest.raises(ModeNotAvailableError, match="'hybrid_rerank' needs an embedder"):
        bm25_only.search(service.build_request("couch", mode=SearchMode.HYBRID_RERANK))


# ------------------------------------------------------------------ hybrid (phase 5)
def _hybrid(query: str, **kw: object) -> object:
    return service.build_request(query, mode=SearchMode.HYBRID, **kw)  # type: ignore[arg-type]


def test_hybrid_fuses_both_lists(parts: tuple[SearchService, FakeEmbedder]) -> None:
    svc, inner = parts
    result = svc.search(_hybrid("speaker black", top_k=10, explain=True))  # type: ignore[arg-type]
    assert [h.fused_rank for h in result.hits] == list(range(1, 11))
    scores = [h.final_score for h in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(h.bm25_rank is not None or h.dense_rank is not None for h in result.hits)
    assert any(h.bm25_rank is not None and h.dense_rank is not None for h in result.hits)
    for hit in result.hits:
        assert hit.explanation is not None
        total = hit.explanation.bm25_rrf_contribution + hit.explanation.dense_rrf_contribution
        assert total == pytest.approx(hit.final_score)
        assert hit.explanation.fused_rank == hit.fused_rank
    ids = [h.product_id for h in result.hits]
    assert len(ids) == len(set(ids))  # a product found by both lists appears once
    assert result.stage_latency_ms.bm25 > 0
    assert result.stage_latency_ms.dense > 0
    assert inner.query_calls == 1


def test_hybrid_rrf_value_matches_its_ranks(parts: tuple[SearchService, FakeEmbedder]) -> None:
    svc, _ = parts
    hit = svc.search(_hybrid("speaker black", top_k=1)).hits[0]  # type: ignore[arg-type]
    expected = sum(1 / (60 + r) for r in (hit.bm25_rank, hit.dense_rank) if r is not None)
    assert hit.final_score == pytest.approx(expected)


def test_hybrid_with_no_lexical_match_uses_dense_only(
    parts: tuple[SearchService, FakeEmbedder],
) -> None:
    svc, _ = parts
    result = svc.search(_hybrid("qqzzx"))  # type: ignore[arg-type]
    assert result.hits
    assert all(h.bm25_rank is None for h in result.hits)
    assert "BM25 found no lexical match; fused list is dense results only" in result.notices


@pytest.mark.parametrize("method", ["rrf", "weighted_rrf", "convex"])
def test_every_fusion_method_runs(make_settings: Callable[..., Settings], method: str) -> None:
    settings = make_settings(embedding_dim=64, fusion_method=method, rrf_weight_bm25=2.0)
    inner = FakeEmbedder(dim=64)
    client = QdrantClient(location=":memory:")
    write_collection(
        client, PRODUCTS, inner.embed_documents([dense_document_text(p) for p in PRODUCTS]), 64
    )
    config = tokenization_config(settings)
    tokens = [document_tokens(p, config) for p in PRODUCTS]
    with build_search_service(
        settings, PRODUCTS, tokens, embedder=inner, dense=QdrantDenseRetriever(client)
    ) as svc:
        result = svc.search(_hybrid("speaker", top_k=5))  # type: ignore[arg-type]
    assert len(result.hits) == 5
    if method == "convex":
        assert all(0.0 <= h.final_score <= 1.0 for h in result.hits)


def test_hybrid_filters_and_sku_fast_path(parts: tuple[SearchService, FakeEmbedder]) -> None:
    svc, inner = parts
    result = svc.search(_hybrid("speaker", in_stock=False, max_price=100, top_k=50))  # type: ignore[arg-type]
    by_id = {p.product_id: p for p in PRODUCTS}
    assert result.hits
    assert all(not by_id[h.product_id].in_stock and by_id[h.product_id].price <= 100
               for h in result.hits)  # fmt: skip
    calls = inner.query_calls
    sku = svc.search(_hybrid(PRODUCTS[9].sku))  # type: ignore[arg-type]
    assert sku.match_type is MatchType.EXACT_SKU
    assert inner.query_calls == calls


def test_compare_runs_every_mode(parts: tuple[SearchService, FakeEmbedder]) -> None:
    svc, _ = parts
    columns = svc.compare("speaker black", top_k=3)
    assert [c.mode for c in columns] == [
        SearchMode.BM25, SearchMode.DENSE, SearchMode.HYBRID, SearchMode.HYBRID_RERANK,
    ]  # fmt: skip
    for column in columns:  # every mode is available since phase 6
        assert column.unavailable is None
        assert column.result is not None
        assert len(column.result.hits) == 3
    reranked = columns[3].result
    assert reranked is not None
    assert reranked.reranked
    assert reranked.reranker == "local"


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
