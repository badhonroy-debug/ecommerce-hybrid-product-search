from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from shopsearch import service
from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import (
    InvalidFilterError,
    InvalidTopKError,
    ModeNotAvailableError,
    UnknownBrandError,
)
from shopsearch.factory import build_search_service
from shopsearch.indexing import tokenization_config
from shopsearch.interfaces import Candidate
from shopsearch.models import MatchType, RerankProvider, SearchFilters, SearchMode
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.service import SearchService
from shopsearch.text.query_analyzer import QueryAnalyzer

PRODUCTS = generate_catalog(200, 42)


class CountingLexical:
    """LexicalRetriever fake that records calls (to prove the SKU fast path skips retrieval)."""

    def __init__(self) -> None:
        self.calls = 0

    def retrieve(
        self, query_tokens: Sequence[str], filters: SearchFilters, limit: int
    ) -> list[Candidate]:
        self.calls += 1
        return [Candidate(PRODUCTS[0].product_id, 1, 3.0)]


@pytest.fixture
def svc(make_settings: Callable[..., Settings]) -> SearchService:
    settings = make_settings()
    config = tokenization_config(settings)
    return build_search_service(settings, PRODUCTS, [document_tokens(p, config) for p in PRODUCTS])


def _req(query: str, **kw: Any) -> Any:
    return service.build_request(query, mode=SearchMode.BM25, **kw)


def test_exact_sku_fast_path_skips_retrieval(make_settings: Callable[..., Settings]) -> None:
    lexical = CountingLexical()
    analyzer = QueryAnalyzer(["Nordwave"], max_chars=200, fuzzy_threshold=85)
    svc = SearchService(make_settings(), PRODUCTS, analyzer, lexical)
    target = PRODUCTS[17]
    result = svc.search(_req(target.sku.lower()))
    assert result.match_type is MatchType.EXACT_SKU
    assert [h.product_id for h in result.hits] == [target.product_id]
    assert lexical.calls == 0
    assert result.stage_latency_ms.bm25 == 0.0
    svc.search(_req("wireless mouse"))
    assert lexical.calls == 1


def test_exact_sku_respects_filters(svc: SearchService) -> None:
    target = next(p for p in PRODUCTS if not p.in_stock)
    result = svc.search(_req(target.sku, in_stock=True))
    assert result.hits == []
    assert result.match_type is MatchType.EXACT_SKU
    assert any("excluded by your filters" in n for n in result.notices)


def test_missing_sku_falls_through_with_notice(svc: SearchService) -> None:
    existing = PRODUCTS[0].sku
    missing = existing[:-5] + ("00000" if existing[-5:] != "00000" else "00001")
    result = svc.search(_req(missing))
    assert result.match_type is MatchType.SEARCH
    assert f"SKU {missing} not found, showing similar results" in result.notices
    brand_code = existing.split("-")[0]
    assert result.hits
    assert all(h.sku.startswith(brand_code) for h in result.hits[:3])  # siblings via SKU parts


def test_bm25_search_and_ranks(svc: SearchService) -> None:
    # (only 1 of these 200 products is wireless; "speaker" matches 18)
    result = svc.search(_req("speaker", top_k=5, explain=True))
    assert result.match_type is MatchType.SEARCH
    assert len(result.hits) == 5
    assert [h.bm25_rank for h in result.hits] == [1, 2, 3, 4, 5]
    assert all(h.explanation is not None for h in result.hits)
    assert result.stage_latency_ms.bm25 > 0
    assert result.total_ms >= result.stage_latency_ms.analyze


def test_typo_brand_correction_reported(svc: SearchService) -> None:
    brand = PRODUCTS[0].brand
    result = svc.search(_req(f"{brand.lower()[:-1]} {PRODUCTS[0].subcategory}"))
    assert result.corrections == [f"showing results for {brand.lower()}"]
    assert result.hits[0].brand == brand


def test_filters_canonicalized_and_respected(svc: SearchService) -> None:
    subcategory = "speakers"
    brand = next(p.brand for p in PRODUCTS if p.subcategory == subcategory)
    unfiltered = svc.search(_req(subcategory, top_k=50))
    assert len({h.brand for h in unfiltered.hits}) > 1
    result = svc.search(_req(subcategory, brand=brand.upper(), top_k=50))
    assert result.hits
    assert {h.brand for h in result.hits} == {brand}


def test_all_filters_excluding_everything(svc: SearchService) -> None:
    result = svc.search(_req("wireless", min_price=100000))
    assert result.hits == []
    assert "no matching products" in result.notices


def test_stopword_only_query(svc: SearchService) -> None:
    result = svc.search(_req("the and of"))
    assert result.hits == []
    assert any("only stopwords" in n for n in result.notices)


def test_top_k_larger_than_candidates(svc: SearchService) -> None:
    result = svc.search(_req(str(PRODUCTS[0].attributes["model"]), top_k=50))
    assert 0 < len(result.hits) < 50


def test_errors(svc: SearchService) -> None:
    with pytest.raises(ModeNotAvailableError, match="needs an embedder"):
        svc.search(service.build_request("mouse"))  # default mode hybrid_rerank
    with pytest.raises(InvalidTopKError, match="MAX_TOP_K"):
        svc.search(_req("mouse", top_k=51))
    with pytest.raises(UnknownBrandError):
        svc.search(_req("mouse", brand="Nordwav"))
    with pytest.raises(InvalidFilterError, match="min_price"):
        _req("mouse", min_price=50, max_price=10)
    with pytest.raises(InvalidFilterError, match="min_rating"):
        _req("mouse", min_rating=7)
    with pytest.raises(InvalidTopKError):
        _req("mouse", top_k=0)


def test_reranker_flag_ignored_outside_rerank_mode(svc: SearchService) -> None:
    result = svc.search(_req("mouse", reranker=RerankProvider.COHERE))
    assert "--reranker is ignored in bm25 mode" in result.notices


def test_product_lookup(svc: SearchService) -> None:
    assert svc.product(PRODUCTS[3].product_id) == PRODUCTS[3]
    assert svc.product("nope") is None


def test_hits_are_unique(svc: SearchService) -> None:
    result = svc.search(_req("wireless headphones mouse", top_k=50))
    ids = [h.product_id for h in result.hits]
    assert len(ids) == len(set(ids))
