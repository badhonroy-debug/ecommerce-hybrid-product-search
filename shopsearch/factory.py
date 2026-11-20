"""The only module that constructs concrete retrievers / embedders / rerankers (D-006).

Tests replace ``build_embedder`` with a fake (tests/conftest.py), so the default test run can
never construct a real model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qdrant_client import QdrantClient

from shopsearch.config import Settings
from shopsearch.data.loader import file_sha256, load_catalog
from shopsearch.errors import RetrieverError
from shopsearch.indexing import (
    IndexReport,
    build_index,
    check_dense_index,
    load_bm25_tokens,
    qdrant_path,
)
from shopsearch.interfaces import DenseRetriever, Embedder, Reranker
from shopsearch.models import Product, RerankProvider
from shopsearch.retrieval.bm25_retriever import BM25Retriever
from shopsearch.retrieval.dense_retriever import QdrantDenseRetriever
from shopsearch.retrieval.embedder import CachedEmbedder, FastEmbedEmbedder
from shopsearch.retrieval.rerankers import (
    CohereCache,
    CohereReranker,
    LocalCrossEncoderReranker,
    NoopReranker,
)
from shopsearch.service import SearchService
from shopsearch.text.query_analyzer import QueryAnalyzer

QUERY_CACHE_SIZE = 1000  # SPEC §8


def build_embedder(settings: Settings) -> Embedder:
    """The real fastembed model (loaded lazily, on the first embed call)."""
    return FastEmbedEmbedder(
        settings.embedding_model,
        dim=settings.embedding_dim,
        cache_dir=settings.fastembed_cache_path,
        query_prefix=settings.embed_query_prefix,
        batch_size=settings.embed_batch_size,
    )


def build_local_reranker(settings: Settings) -> Reranker:
    """fastembed cross-encoder (loaded on first use)."""
    return LocalCrossEncoderReranker(
        settings.local_rerank_model,
        cache_dir=settings.fastembed_cache_path,
        max_doc_tokens=settings.rerank_max_doc_tokens,
    )


def build_cohere_reranker(settings: Settings, *, doc_format: str | None = None) -> Reranker | None:
    """None when COHERE_API_KEY is not set (the service then raises COHERE_KEY_MISSING)."""
    key = settings.cohere_api_key.get_secret_value() if settings.cohere_api_key else ""
    if not key:
        return None
    return CohereReranker(
        key,
        model=settings.cohere_rerank_model,
        doc_format=doc_format or settings.cohere_doc_format,
        timeout_s=settings.rerank_timeout_s,
        max_doc_tokens=settings.rerank_max_doc_tokens,
        cache=CohereCache(settings.cohere_cache_path),
    )


def build_rerankers(settings: Settings) -> dict[RerankProvider, Reranker]:
    rerankers: dict[RerankProvider, Reranker] = {
        RerankProvider.LOCAL: build_local_reranker(settings),
        RerankProvider.NONE: NoopReranker(),
    }
    cohere = build_cohere_reranker(settings)
    if cohere is not None:
        rerankers[RerankProvider.COHERE] = cohere
    return rerankers


def open_qdrant(settings: Settings) -> QdrantClient:
    path = qdrant_path(settings)
    path.mkdir(parents=True, exist_ok=True)
    try:
        return QdrantClient(path=str(path))
    except RuntimeError as exc:  # local mode holds a file lock on the folder
        raise RetrieverError(
            f"Cannot open the local Qdrant index at {path}: {exc}",
            hint="another shopsearch process (or the API) is using it; stop it and retry",
        ) from exc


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
    settings: Settings,
    products: Sequence[Product],
    doc_tokens: Sequence[Sequence[str]],
    *,
    embedder: Embedder | None = None,
    dense: DenseRetriever | None = None,
    rerankers: Mapping[RerankProvider, Reranker] | None = None,
) -> SearchService:
    """Wire a service from in-memory parts (used by tests and evaluation ablations)."""
    lexical = build_bm25_retriever(settings, products, doc_tokens)
    analyzer = build_query_analyzer(settings, products, lexical.vocabulary)
    return SearchService(
        settings, products, analyzer, lexical, embedder=embedder, dense=dense, rerankers=rerankers
    )


def run_index(settings: Settings, *, rebuild: bool = False) -> IndexReport:
    products = load_catalog(settings.catalog_path)
    client = open_qdrant(settings)
    try:
        return build_index(
            settings,
            products,
            file_sha256(settings.catalog_path),
            embedder=build_embedder(settings),
            client=client,
            rebuild=rebuild,
        )
    finally:
        client.close()


def create_search_service(settings: Settings) -> SearchService:
    """Load the catalog and the persisted indexes from disk (the model loads on first query)."""
    products = load_catalog(settings.catalog_path)
    catalog_sha = file_sha256(settings.catalog_path)
    tokens = load_bm25_tokens(settings, products, catalog_sha)
    client = open_qdrant(settings)
    try:
        check_dense_index(settings, client, products, catalog_sha)
    except Exception:
        client.close()
        raise
    return build_search_service(
        settings,
        products,
        tokens,
        embedder=CachedEmbedder(build_embedder(settings), size=QUERY_CACHE_SIZE),
        dense=QdrantDenseRetriever(client),
        rerankers=build_rerankers(settings),
    )
