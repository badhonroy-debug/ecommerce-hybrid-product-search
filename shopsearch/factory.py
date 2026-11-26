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
    tokenization_config,
)
from shopsearch.interfaces import DenseRetriever, Embedder, QueryExpander, Reranker
from shopsearch.models import Product, RerankProvider
from shopsearch.retrieval.bm25_retriever import BM25Retriever, TokenizationConfig, document_tokens
from shopsearch.retrieval.dense_retriever import QdrantDenseRetriever
from shopsearch.retrieval.embedder import CachedEmbedder, FastEmbedEmbedder
from shopsearch.retrieval.query_expansion import ClaudeQueryExpander, ExpansionCache
from shopsearch.retrieval.rerankers import (
    CohereCache,
    CohereReranker,
    LocalCrossEncoderReranker,
    MemoReranker,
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


def build_query_expander(settings: Settings) -> QueryExpander | None:
    """Claude query expansion (D-025); None when ANTHROPIC_API_KEY is not set."""
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
    if not key:
        return None
    return ClaudeQueryExpander(
        key,
        model=settings.query_expansion_model,
        n=settings.query_expansion_n,
        timeout_s=settings.query_expansion_timeout_s,
        cache=ExpansionCache(settings.query_expansion_cache_path),
    )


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
        parse_filters=settings.parse_query_filters,
    )


def build_search_service(
    settings: Settings,
    products: Sequence[Product],
    doc_tokens: Sequence[Sequence[str]],
    *,
    embedder: Embedder | None = None,
    dense: DenseRetriever | None = None,
    rerankers: Mapping[RerankProvider, Reranker] | None = None,
    expander: QueryExpander | None = None,
    owns_components: bool = True,
) -> SearchService:
    """Wire a service from in-memory parts (used by tests and evaluation ablations)."""
    lexical = build_bm25_retriever(settings, products, doc_tokens)
    analyzer = build_query_analyzer(settings, products, lexical.vocabulary)
    return SearchService(
        settings, products, analyzer, lexical, embedder=embedder, dense=dense,
        rerankers=rerankers, expander=expander, owns_components=owns_components,
    )  # fmt: skip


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


class EvalWorkbench:
    """Builds evaluation services that share one Qdrant client, embedders and rerankers.

    * BM25 token lists are rebuilt in memory per tokenization config (stemming/boost ablations).
    * One embedder per query prefix (prefix ablation), each with its own LRU cache.
    * The local reranker is memoized (identical candidate lists across runs are scored once).
    * Cohere rerankers (one per doc format) are throttled to ``cohere_rpm`` with long backoff,
      because trial keys are rate-limited per minute; every result goes to the disk cache.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        rerankers: Sequence[RerankProvider],
        cohere_rpm: float,
    ) -> None:
        self.base = settings
        self.products = load_catalog(settings.catalog_path)
        self.catalog_sha = file_sha256(settings.catalog_path)
        load_bm25_tokens(settings, self.products, self.catalog_sha)  # index must be fresh
        self._client = open_qdrant(settings)
        try:
            check_dense_index(settings, self._client, self.products, self.catalog_sha)
        except Exception:
            self._client.close()
            raise
        self._tokens: dict[TokenizationConfig, list[list[str]]] = {}
        self._embedders: dict[str, Embedder] = {}
        self._local = (
            MemoReranker(build_local_reranker(settings))
            if RerankProvider.LOCAL in rerankers
            else None
        )
        key = settings.cohere_api_key.get_secret_value() if settings.cohere_api_key else ""
        self._cohere_key = key if RerankProvider.COHERE in rerankers else ""
        self._cohere: dict[str, CohereReranker] = {}
        self._interval = 60.0 / cohere_rpm if cohere_rpm > 0 else 0.0
        self._expander = build_query_expander(settings)  # shared: one disk cache, one counter

    @property
    def has_cohere(self) -> bool:
        return bool(self._cohere_key)

    @property
    def has_expander(self) -> bool:
        return self._expander is not None

    def _tokens_for(self, settings: Settings) -> list[list[str]]:
        config = tokenization_config(settings)
        if config not in self._tokens:
            self._tokens[config] = [document_tokens(p, config) for p in self.products]
        return self._tokens[config]

    def _embedder_for(self, settings: Settings) -> Embedder:
        prefix = settings.embed_query_prefix
        if prefix not in self._embedders:
            self._embedders[prefix] = CachedEmbedder(
                build_embedder(settings), size=QUERY_CACHE_SIZE
            )
        return self._embedders[prefix]

    def _cohere_for(self, settings: Settings) -> CohereReranker:
        fmt = settings.cohere_doc_format
        if fmt not in self._cohere:
            self._cohere[fmt] = CohereReranker(
                self._cohere_key,
                model=settings.cohere_rerank_model,
                doc_format=fmt,
                timeout_s=self.base.rerank_timeout_s,
                max_doc_tokens=settings.rerank_max_doc_tokens,
                cache=CohereCache(settings.cohere_cache_path),
                max_retries=5,
                backoff_base_s=5.0,  # 5, 10, 20, 40, 80 s: outlasts a per-minute window
                min_interval_s=self._interval,
            )
        return self._cohere[fmt]

    def service(self, settings: Settings) -> SearchService:
        rerankers: dict[RerankProvider, Reranker] = {RerankProvider.NONE: NoopReranker()}
        if self._local is not None:
            rerankers[RerankProvider.LOCAL] = self._local
        if self._cohere_key:
            rerankers[RerankProvider.COHERE] = self._cohere_for(settings)
        return build_search_service(
            settings,
            self.products,
            self._tokens_for(settings),
            embedder=self._embedder_for(settings),
            dense=QdrantDenseRetriever(self._client),
            rerankers=rerankers,
            expander=self._expander,
            owns_components=False,
        )

    def cohere_api_calls(self) -> int:
        return sum(r.api_calls for r in self._cohere.values())

    def expansion_api_calls(self) -> int:
        return int(getattr(self._expander, "api_calls", 0))

    def close(self) -> None:
        close = getattr(self._expander, "close", None)
        if callable(close):
            close()
        self._client.close()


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
        expander=build_query_expander(settings),
    )
