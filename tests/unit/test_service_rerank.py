"""hybrid_rerank orchestration: candidate cut, reorder, explain, graceful fallback (SPEC §10)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import httpx
import pytest
from qdrant_client import QdrantClient

from shopsearch import service
from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import CohereKeyMissingError, ModelLoadError
from shopsearch.factory import build_search_service
from shopsearch.indexing import tokenization_config
from shopsearch.interfaces import Reranker
from shopsearch.models import MatchType, RerankProvider, SearchMode, SearchResult
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    dense_document_text,
    write_collection,
)
from shopsearch.retrieval.rerankers import CohereCache, CohereReranker, NoopReranker
from shopsearch.service import SearchService
from tests.fakes import FakeEmbedder, FakeReranker
from tests.unit.test_rerankers import FakeCohereClient

PRODUCTS = generate_catalog(200, 42)
QUERY = "black speaker portable"


@pytest.fixture
def make_service(
    make_settings: Callable[..., Settings],
) -> Iterator[Callable[..., SearchService]]:
    opened: list[SearchService] = []

    def build(rerankers: Mapping[RerankProvider, Reranker], **overrides: Any) -> SearchService:
        settings = make_settings(embedding_dim=64, **overrides)
        embedder = FakeEmbedder(dim=64)
        client = QdrantClient(location=":memory:")
        vectors = embedder.embed_documents([dense_document_text(p) for p in PRODUCTS])
        write_collection(client, PRODUCTS, vectors, 64)
        config = tokenization_config(settings)
        svc = build_search_service(
            settings,
            PRODUCTS,
            [document_tokens(p, config) for p in PRODUCTS],
            embedder=embedder,
            dense=QdrantDenseRetriever(client),
            rerankers=rerankers,
        )
        opened.append(svc)
        return svc

    yield build
    for svc in opened:
        svc.close()


def _search(svc: SearchService, query: str = QUERY, **kw: Any) -> SearchResult:
    return svc.search(service.build_request(query, mode=SearchMode.HYBRID_RERANK, **kw))


def _hybrid_ids(svc: SearchService, top_k: int) -> list[str]:
    result = svc.search(service.build_request(QUERY, mode=SearchMode.HYBRID, top_k=top_k))
    return [h.product_id for h in result.hits]


# ------------------------------------------------------------------ happy path
def test_reranks_only_the_top_candidates_and_reorders(
    make_service: Callable[..., SearchService],
) -> None:
    fake = FakeReranker()
    svc = make_service({RerankProvider.LOCAL: fake}, rerank_candidates=10)
    result = _search(svc, top_k=10, explain=True)
    assert result.reranked
    assert result.reranker == "local"
    assert result.rerank_skipped_reason is None
    (sent,) = fake.seen
    assert sent == _hybrid_ids(svc, 10)  # exactly the fused top-10, in fused order
    scores = [h.rerank_score for h in result.hits]
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]
    assert all(h.final_score == h.rerank_score for h in result.hits)
    for new_rank, hit in enumerate(result.hits, start=1):
        assert hit.explanation is not None
        assert hit.explanation.rerank_rank == new_rank
        assert hit.explanation.fused_rank == hit.fused_rank
        assert hit.explanation.rank_change == (hit.fused_rank or 0) - new_rank
    assert result.stage_latency_ms.rerank > 0


def test_hits_beyond_the_rerank_head_keep_fused_order(
    make_service: Callable[..., SearchService],
) -> None:
    svc = make_service({RerankProvider.LOCAL: FakeReranker()}, rerank_candidates=5)
    result = _search(svc, top_k=12)
    head, tail = result.hits[:5], result.hits[5:]
    assert all(h.rerank_score is not None for h in head)
    assert all(h.rerank_score is None for h in tail)
    assert [h.product_id for h in tail] == _hybrid_ids(svc, 12)[5:]


def test_noop_provider_keeps_fused_order(make_service: Callable[..., SearchService]) -> None:
    svc = make_service({RerankProvider.NONE: NoopReranker()}, rerank_provider="none")
    result = _search(svc, top_k=8)
    assert not result.reranked
    assert result.rerank_skipped_reason == "RERANK_PROVIDER=none: fused order kept"
    assert [h.product_id for h in result.hits] == _hybrid_ids(svc, 8)
    assert not any("showing fused order" in n for n in result.notices)


def test_reranker_override_per_request(make_service: Callable[..., SearchService]) -> None:
    local, other = FakeReranker("local"), FakeReranker("cohere")
    svc = make_service({RerankProvider.LOCAL: local, RerankProvider.COHERE: other})
    result = _search(svc, reranker=RerankProvider.COHERE)
    assert result.reranker == "cohere"
    assert (local.calls, other.calls) == (0, 1)


# ------------------------------------------------------------------ graceful degradation
def test_reranker_exception_falls_back_to_fused_order(
    make_service: Callable[..., SearchService],
) -> None:
    svc = make_service({RerankProvider.LOCAL: FakeReranker(fail=RuntimeError("boom"))})
    result = _search(svc, top_k=6)
    assert not result.reranked
    assert result.rerank_skipped_reason == "local reranker failed: RuntimeError: boom"
    assert [h.product_id for h in result.hits] == _hybrid_ids(svc, 6)
    assert all(h.rerank_score is None for h in result.hits)
    assert "showing fused order: local reranker failed: RuntimeError: boom" in result.notices


def test_reranker_timeout_falls_back(make_service: Callable[..., SearchService]) -> None:
    svc = make_service({RerankProvider.LOCAL: FakeReranker(delay_s=1.0)}, rerank_timeout_s=0.1)
    result = _search(svc, top_k=5)
    assert not result.reranked
    assert result.rerank_skipped_reason == "local reranker timed out after 0.1s"
    assert [h.product_id for h in result.hits] == _hybrid_ids(svc, 5)
    assert result.stage_latency_ms.rerank < 900  # did not wait for the slow reranker


class FailingLoad(FakeReranker):
    def load(self) -> None:
        raise ModelLoadError("Could not load reranker 'x': OSError: offline")


def test_model_load_failure_falls_back(make_service: Callable[..., SearchService]) -> None:
    svc = make_service({RerankProvider.LOCAL: FailingLoad()})
    result = _search(svc)
    assert not result.reranked
    assert result.rerank_skipped_reason is not None
    assert "OSError: offline" in result.rerank_skipped_reason
    assert result.hits


def test_cohere_429_then_success_through_the_service(
    make_service: Callable[..., SearchService],
) -> None:
    import cohere

    client = FakeCohereClient([cohere.TooManyRequestsError(body={"message": "slow"})])
    reranker = CohereReranker(
        "k", model="rerank-v5.0-pro", doc_format="text", timeout_s=10, max_doc_tokens=256,
        cache=CohereCache(None), client_factory=lambda: client, sleep=lambda _: None,
    )  # fmt: skip
    svc = make_service({RerankProvider.COHERE: reranker}, rerank_provider="cohere")
    result = _search(svc)
    assert result.reranked
    assert result.reranker == "cohere"
    assert reranker.api_calls == 2


def test_cohere_persistent_timeouts_fall_back(make_service: Callable[..., SearchService]) -> None:
    client = FakeCohereClient([httpx.ReadTimeout("slow") for _ in range(10)])
    reranker = CohereReranker(
        "k", model="m", doc_format="text", timeout_s=10, max_doc_tokens=256,
        cache=CohereCache(None), client_factory=lambda: client, sleep=lambda _: None,
    )  # fmt: skip
    svc = make_service({RerankProvider.COHERE: reranker}, rerank_provider="cohere")
    result = _search(svc, top_k=5)
    assert not result.reranked
    assert result.rerank_skipped_reason is not None
    assert (
        "cohere reranker failed: Cohere rerank failed after 4 attempt(s)"
        in result.rerank_skipped_reason
    )
    assert [h.product_id for h in result.hits] == _hybrid_ids(svc, 5)


# ------------------------------------------------------------------ errors and fast paths
def test_missing_cohere_key_is_a_clear_user_error(
    make_service: Callable[..., SearchService],
) -> None:
    svc = make_service({RerankProvider.LOCAL: FakeReranker(), RerankProvider.NONE: NoopReranker()})
    with pytest.raises(CohereKeyMissingError) as info:
        _search(svc, reranker=RerankProvider.COHERE)
    assert info.value.exit_code == 1
    assert info.value.hint is not None
    assert "COHERE_API_KEY" in info.value.hint
    columns = svc.compare(QUERY, top_k=3)  # compare still works with the default provider
    assert all(c.result is not None for c in columns)


def test_exact_sku_never_reranks(make_service: Callable[..., SearchService]) -> None:
    fake = FakeReranker()
    svc = make_service({RerankProvider.LOCAL: fake})
    result = _search(svc, query=PRODUCTS[3].sku)
    assert result.match_type is MatchType.EXACT_SKU
    assert fake.calls == 0


def test_filters_respected_after_rerank(make_service: Callable[..., SearchService]) -> None:
    svc = make_service({RerankProvider.LOCAL: FakeReranker()})
    result = _search(svc, in_stock=True, max_price=60, top_k=25)
    by_id = {p.product_id: p for p in PRODUCTS}
    assert result.hits
    for hit in result.hits:
        assert by_id[hit.product_id].in_stock
        assert by_id[hit.product_id].price <= 60
