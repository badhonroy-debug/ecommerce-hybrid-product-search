"""Week-3 review fixes in the search service (D-025 expansion, D-026 abstention, D-027 filters).

Offline: fake embedder, fake reranker, fake expander, in-memory Qdrant.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from qdrant_client import QdrantClient

from shopsearch import service
from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import AnthropicKeyMissingError, QueryExpansionError
from shopsearch.factory import build_search_service
from shopsearch.indexing import tokenization_config
from shopsearch.interfaces import Expansion, QueryExpander
from shopsearch.models import ExpansionMode, Product, RerankProvider, SearchMode, SearchResult
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    dense_document_text,
    write_collection,
)
from shopsearch.retrieval.rerankers import NoopReranker
from shopsearch.service import SearchService
from tests.conftest import REPO_ROOT
from tests.fakes import FakeEmbedder, FakeExpander, FakeReranker

PRODUCTS = generate_catalog(200, 42)
BY_ID = {p.product_id: p for p in PRODUCTS}


class ConstantReranker(FakeReranker):
    """Every product gets the same score (to place the top score around a threshold)."""

    def __init__(self, score: float) -> None:
        super().__init__("local")
        self.score = score

    def rerank(self, query: str, products: Sequence[Product]) -> list[float]:
        return [self.score] * len(products)


@pytest.fixture
def make_service(
    make_settings: Callable[..., Settings],
) -> Iterator[Callable[..., SearchService]]:
    opened: list[SearchService] = []

    def build(
        *, expander: QueryExpander | None = None, reranker: FakeReranker | None = None,
        embedder: FakeEmbedder | None = None, **overrides: Any,
    ) -> SearchService:  # fmt: skip
        settings = make_settings(embedding_dim=64, **overrides)
        embedder = embedder or FakeEmbedder(dim=64)
        client = QdrantClient(location=":memory:")
        vectors = embedder.embed_documents([dense_document_text(p) for p in PRODUCTS])
        write_collection(client, PRODUCTS, vectors, 64)
        config = tokenization_config(settings)
        svc = build_search_service(
            settings, PRODUCTS, [document_tokens(p, config) for p in PRODUCTS],
            embedder=embedder, dense=QdrantDenseRetriever(client),
            rerankers={RerankProvider.LOCAL: reranker or FakeReranker(),
                       RerankProvider.NONE: NoopReranker()},
            expander=expander,
        )  # fmt: skip
        opened.append(svc)
        return svc

    yield build
    for svc in opened:
        svc.close()


def _search(svc: SearchService, query: str, **kw: Any) -> SearchResult:
    kw.setdefault("mode", SearchMode.HYBRID)
    return svc.search(service.build_request(query, **kw))


# ------------------------------------------------------------------ query expansion (D-025)
def test_multi_query_searches_every_paraphrase_and_reports_them(
    make_service: Callable[..., SearchService],
) -> None:
    expander = FakeExpander({"comfy seat": Expansion(("sofa", "couch for the living room"), None)})
    embedder = FakeEmbedder(dim=64)
    svc = make_service(expander=expander, embedder=embedder)
    before = embedder.query_calls
    result = _search(svc, "comfy seat", expansion=ExpansionMode.MULTI_QUERY, explain=True)
    assert result.expansions == ["sofa", "couch for the living room"]
    assert expander.calls == ["comfy seat"]
    assert embedder.query_calls - before == 3  # the query + 2 paraphrases
    titles = [h.title.lower() for h in result.hits]
    assert any("sofa" in t for t in titles)  # found through a paraphrase only
    assert result.stage_latency_ms.expand >= 0


def test_hyde_embeds_the_hypothetical_as_a_document(
    make_service: Callable[..., SearchService],
) -> None:
    expander = FakeExpander({"comfy seat": Expansion(("sofa",), "Velvet sofa. Three seats.")})
    embedder = FakeEmbedder(dim=64)
    svc = make_service(expander=expander, embedder=embedder)
    queries, documents = embedder.query_calls, embedder.document_calls
    result = _search(svc, "comfy seat", expansion=ExpansionMode.HYDE)
    assert result.expansions == ["Velvet sofa. Three seats."]  # paraphrases unused in hyde mode
    assert embedder.query_calls - queries == 1
    assert embedder.document_calls - documents == 1


def test_expansion_changes_the_fused_list(make_service: Callable[..., SearchService]) -> None:
    expander = FakeExpander({"comfy seat": Expansion(("sofa",), None)})
    svc = make_service(expander=expander)
    plain = _search(svc, "comfy seat", expansion=ExpansionMode.OFF)
    expanded = _search(svc, "comfy seat", expansion=ExpansionMode.MULTI_QUERY)
    assert plain.expansions == []
    assert expander.calls == ["comfy seat"]
    assert [h.product_id for h in plain.hits] != [h.product_id for h in expanded.hits]


@pytest.mark.parametrize("query", ["tr675 smartwatches", "24 inch monitor"])
def test_queries_with_numbers_are_never_expanded(
    make_service: Callable[..., SearchService], query: str
) -> None:
    expander = FakeExpander()
    result = _search(make_service(expander=expander), query, expansion=ExpansionMode.BOTH)
    assert expander.calls == []
    assert result.expansions == []
    assert any("expansion skipped" in n for n in result.notices)


def test_exact_sku_never_calls_the_expander(make_service: Callable[..., SearchService]) -> None:
    expander = FakeExpander()
    result = _search(make_service(expander=expander), PRODUCTS[3].sku,
                     expansion=ExpansionMode.BOTH)  # fmt: skip
    assert result.match_type.value == "exact_sku"
    assert expander.calls == []


def test_expansion_failure_falls_back_with_a_notice(
    make_service: Callable[..., SearchService],
) -> None:
    expander = FakeExpander(fail=QueryExpansionError("Claude API error 529: overloaded"))
    svc = make_service(expander=expander)
    result = _search(svc, "comfy seat", expansion=ExpansionMode.MULTI_QUERY)
    assert result.hits
    assert result.expansions == []
    assert any("searched without it: Claude API error 529" in n for n in result.notices)


def test_expansion_without_a_key_is_a_clear_user_error(
    make_service: Callable[..., SearchService],
) -> None:
    svc = make_service(expander=None)
    with pytest.raises(AnthropicKeyMissingError) as info:
        _search(svc, "comfy seat", expansion=ExpansionMode.MULTI_QUERY)
    assert "ANTHROPIC_API_KEY" in (info.value.hint or "")
    assert _search(svc, "comfy seat").hits  # the default (off) still works


def test_expansion_setting_is_the_default_and_ignored_outside_hybrid(
    make_service: Callable[..., SearchService],
) -> None:
    expander = FakeExpander()
    svc = make_service(expander=expander, query_expansion="multi_query")
    assert _search(svc, "comfy seat").expansions == ["comfy seat product"]
    dense = _search(svc, "comfy seat", mode=SearchMode.DENSE, expansion=ExpansionMode.BOTH)
    assert dense.expansions == []
    assert "--expand is ignored in dense mode" in dense.notices
    assert expander.calls == ["comfy seat"]


# ------------------------------------------------------------------ abstention (D-026)
def test_weak_match_is_flagged_but_results_kept(
    make_service: Callable[..., SearchService],
) -> None:
    svc = make_service(reranker=ConstantReranker(-5.0), abstain_threshold_local=-1.0)
    result = _search(svc, "zzqx flurb speaker", mode=SearchMode.HYBRID_RERANK)
    assert result.reranked
    assert result.weak_match
    assert result.hits
    assert any(n.startswith("no strong match") for n in result.notices)


def test_hide_mode_returns_no_results(make_service: Callable[..., SearchService]) -> None:
    svc = make_service(reranker=ConstantReranker(-5.0), abstain_threshold_local=-1.0,
                       abstain_mode="hide")  # fmt: skip
    result = _search(svc, "speaker", mode=SearchMode.HYBRID_RERANK)
    assert result.weak_match
    assert result.hits == []
    assert any(n.startswith("no good match found") for n in result.notices)
    assert "no matching products" not in result.notices


@pytest.mark.parametrize(
    ("score", "mode", "weak"),
    [(0.5, "flag", False), (-1.0, "flag", False), (-5.0, "off", False), (-5.0, "flag", True)],
)
def test_threshold_boundary_and_off(
    make_service: Callable[..., SearchService], score: float, mode: str, weak: bool
) -> None:
    svc = make_service(reranker=ConstantReranker(score), abstain_threshold_local=-1.0,
                       abstain_mode=mode)  # fmt: skip
    result = _search(svc, "speaker", mode=SearchMode.HYBRID_RERANK)
    assert result.weak_match is weak
    assert result.hits


def test_no_abstention_without_rerank_scores(make_service: Callable[..., SearchService]) -> None:
    svc = make_service(reranker=ConstantReranker(-5.0), abstain_threshold_local=-1.0)
    assert not _search(svc, "speaker", mode=SearchMode.HYBRID).weak_match
    fallback = make_service(reranker=FakeReranker(fail=RuntimeError("down")),
                            abstain_threshold_local=100.0)  # fmt: skip
    result = _search(fallback, "speaker", mode=SearchMode.HYBRID_RERANK)
    assert not result.reranked
    assert not result.weak_match


def test_default_thresholds_match_the_dev_tuned_ones() -> None:
    final = json.loads((REPO_ROOT / "docs/eval/final_config.json").read_text(encoding="utf-8"))
    defaults = Settings.model_fields
    assert defaults["abstain_threshold_local"].default == final["thresholds"]["local"]
    assert defaults["abstain_threshold_cohere"].default == final["thresholds"]["cohere"]
    assert defaults["abstain_mode"].default == "flag"


# ------------------------------------------------------------------ filters in the text (D-027)
@pytest.mark.parametrize("mode", list(SearchMode))
def test_price_in_the_query_is_applied_as_a_filter(
    make_service: Callable[..., SearchService], mode: SearchMode
) -> None:
    result = _search(make_service(), "black speaker under $60", mode=mode, top_k=50)
    assert result.query_filters is not None
    assert result.query_filters.max_price == 60.0
    assert result.hits
    assert all(BY_ID[h.product_id].price <= 60 for h in result.hits)
    assert "filters from your query: price ≤ $60" in result.notices


def test_explicit_filter_wins_over_the_query_text(
    make_service: Callable[..., SearchService],
) -> None:
    result = _search(make_service(), "black speaker under $60", max_price=200, top_k=50)
    assert result.query_filters is None
    assert any("ignored: the max_price filter is set" in n for n in result.notices)
    assert any(BY_ID[h.product_id].price > 60 for h in result.hits)


def test_conflicting_price_is_ignored(make_service: Callable[..., SearchService]) -> None:
    result = _search(make_service(), "black speaker under $60", min_price=100)
    assert result.query_filters is None
    assert any("conflicts with the price filters" in n for n in result.notices)


def test_parsing_can_be_switched_off(make_service: Callable[..., SearchService]) -> None:
    result = _search(make_service(parse_query_filters=False), "black speaker under $60", top_k=50)
    assert result.query_filters is None
    assert any(BY_ID[h.product_id].price > 60 for h in result.hits)


def test_stats_report_the_new_settings(make_service: Callable[..., SearchService]) -> None:
    stats = make_service(expander=FakeExpander()).stats()
    assert stats["query_expansion_available"] is True
    assert stats["config"]["abstain_mode"] == "flag"
    assert stats["config"]["parse_query_filters"] is True
    assert stats["config"]["query_expansion"] == "off"
