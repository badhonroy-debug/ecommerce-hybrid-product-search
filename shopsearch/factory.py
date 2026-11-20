"""The only module that constructs concrete retrievers / embedders / rerankers (D-006).

Phase 3: BM25 retriever + query analyzer. Phases 4-6 add the embedder, Qdrant and rerankers.
"""

from __future__ import annotations

from collections.abc import Sequence

from shopsearch.config import Settings
from shopsearch.data.loader import file_sha256, load_catalog
from shopsearch.indexing import load_bm25_tokens
from shopsearch.models import Product
from shopsearch.retrieval.bm25_retriever import BM25Retriever
from shopsearch.service import SearchService
from shopsearch.text.query_analyzer import QueryAnalyzer


def build_bm25_retriever(
    settings: Settings, products: Sequence[Product], doc_tokens: Sequence[Sequence[str]]
) -> BM25Retriever:
    return BM25Retriever(products, doc_tokens, k1=settings.bm25_k1, b=settings.bm25_b)


def build_query_analyzer(
    settings: Settings, products: Sequence[Product], known_terms: set[str]
) -> QueryAnalyzer:
    return QueryAnalyzer(
        (p.brand for p in products),
        max_chars=settings.max_query_chars,
        fuzzy_threshold=settings.fuzzy_brand_threshold,
        known_terms=known_terms,
        stemming=settings.bm25_stemming,
    )


def build_search_service(
    settings: Settings, products: Sequence[Product], doc_tokens: Sequence[Sequence[str]]
) -> SearchService:
    """Wire a service from in-memory parts (used by tests and, later, evaluation ablations)."""
    lexical = build_bm25_retriever(settings, products, doc_tokens)
    analyzer = build_query_analyzer(settings, products, lexical.vocabulary)
    return SearchService(settings, products, analyzer, lexical)


def create_search_service(settings: Settings) -> SearchService:
    """Load the catalog and the persisted indexes from disk."""
    products = load_catalog(settings.catalog_path)
    tokens = load_bm25_tokens(settings, products, file_sha256(settings.catalog_path))
    return build_search_service(settings, products, tokens)
