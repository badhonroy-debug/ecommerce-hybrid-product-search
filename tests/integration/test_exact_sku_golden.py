"""Acceptance criterion 2: exact-SKU queries hit@1 = 1.0 with no retrieval call (frozen data)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from shopsearch.config import Settings
from shopsearch.data.loader import load_catalog, load_golden
from shopsearch.interfaces import Candidate
from shopsearch.models import QueryType, SearchFilters, SearchMode, SearchRequest
from shopsearch.service import SearchService
from shopsearch.text.query_analyzer import QueryAnalyzer
from tests.conftest import REPO_ROOT


class NoRetrieval:
    def retrieve(
        self, query_tokens: Sequence[str], filters: SearchFilters, limit: int
    ) -> list[Candidate]:
        raise AssertionError("the exact-SKU fast path must not call a retriever")


def test_golden_exact_sku_queries_hit_at_1(make_settings: Callable[..., Settings]) -> None:
    products = load_catalog(REPO_ROOT / "data" / "catalog.jsonl")
    golden = load_golden(REPO_ROOT / "data" / "golden_queries.jsonl")
    analyzer = QueryAnalyzer({p.brand for p in products}, max_chars=200, fuzzy_threshold=85)
    svc = SearchService(make_settings(), products, analyzer, NoRetrieval())
    exact = [q for q in golden if q.query_type is QueryType.EXACT_SKU]
    assert len(exact) == 11
    for q in exact:
        result = svc.search(
            SearchRequest(query=q.query, mode=SearchMode.BM25, filters=q.filters or SearchFilters())
        )
        assert result.hits[0].product_id in q.relevant, q.query_id
