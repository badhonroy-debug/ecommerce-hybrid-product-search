"""The single entry point used by cli.py and api.py (docs/DECISIONS.md D-006, D-018).

`SearchService` orchestrates one search and depends only on the Protocols in interfaces.py
(plus the cheap QueryAnalyzer). Concrete retrievers are built in factory.py. This module also
exposes thin functions for generate / golden check / index / opening a service.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.data.golden import (
    generate_golden,
    golden_drafts,
    load_handwritten,
    parse_handwritten,
    split_counts,
)
from shopsearch.data.golden_check import GoldenCheckReport, check_golden
from shopsearch.data.loader import file_sha256, load_catalog, load_golden, write_jsonl
from shopsearch.data.probes import ProbeCheck
from shopsearch.errors import (
    AnthropicKeyMissingError,
    AppError,
    CohereKeyMissingError,
    EvalConfigMismatchError,
    InvalidFilterError,
    InvalidTopKError,
    ModeNotAvailableError,
    RerankerError,
)
from shopsearch.indexing import IndexReport
from shopsearch.interfaces import (
    Candidate,
    DenseRetriever,
    Embedder,
    Expansion,
    LexicalRetriever,
    QueryExpander,
    Reranker,
)
from shopsearch.models import (
    ExpansionMode,
    Explanation,
    MatchType,
    Product,
    RerankProvider,
    SearchFilters,
    SearchHit,
    SearchMode,
    SearchRequest,
    SearchResult,
    StageLatency,
)
from shopsearch.retrieval.filters import product_matches, validate_filters
from shopsearch.retrieval.fusion import FusedCandidate, ListKind, fuse, rrf_lists
from shopsearch.text.query_analyzer import QueryAnalyzer
from shopsearch.text.query_filters import QueryFilters

# Every mode is available from phase 6 on (SPEC §12).
COMPARE_MODES = (SearchMode.BM25, SearchMode.DENSE, SearchMode.HYBRID, SearchMode.HYBRID_RERANK)
_NEEDS_DENSE = (SearchMode.DENSE, SearchMode.HYBRID, SearchMode.HYBRID_RERANK)
_FUSED = (SearchMode.HYBRID, SearchMode.HYBRID_RERANK)


@dataclass(frozen=True)
class CompareColumn:
    mode: SearchMode
    result: SearchResult | None
    unavailable: str | None  # why this mode could not run


@dataclass(frozen=True)
class _RerankOutcome:
    hits: list[SearchHit]
    reranked: bool
    reason: str | None


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


class SearchService:
    def __init__(
        self,
        settings: Settings,
        products: Sequence[Product],
        analyzer: QueryAnalyzer,
        lexical: LexicalRetriever,
        *,
        embedder: Embedder | None = None,
        dense: DenseRetriever | None = None,
        rerankers: Mapping[RerankProvider, Reranker] | None = None,
        expander: QueryExpander | None = None,
        owns_components: bool = True,
    ) -> None:
        self.settings = settings
        self._expander = expander
        self._owns_components = owns_components  # False: shared parts (evaluation workbench)
        self.products = list(products)
        self._by_id = {p.product_id: p for p in self.products}
        self._by_sku = {p.sku: p for p in self.products}
        self._brands = sorted({p.brand for p in self.products})
        self._categories = sorted({p.category for p in self.products})
        self._analyzer = analyzer
        self._lexical = lexical
        self._embedder = embedder
        self._dense = dense
        self._rerankers: dict[RerankProvider, Reranker] = dict(rerankers or {})
        self._executor: ThreadPoolExecutor | None = None

    # -- lifecycle (the local Qdrant client holds a file lock)
    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        if not self._owns_components:
            return
        parts = (self._dense, self._embedder, self._lexical, self._expander,
                 *self._rerankers.values())  # fmt: skip
        for component in parts:
            close = getattr(component, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> SearchService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def product(self, product_id: str) -> Product | None:
        return self._by_id.get(product_id)

    # -- API support: warm-up, health, stats
    @staticmethod
    def _loaded(component: object) -> bool:
        inner = getattr(component, "inner", component)  # CachedEmbedder / MemoReranker wrap
        return bool(getattr(inner, "loaded", True))

    def warm_up(self) -> None:
        """Load models now (API lifespan), so the first request doesn't pay for it."""
        if self._embedder is not None:
            self._embedder.embed_query("warm up")
        for reranker in self._rerankers.values():
            load = getattr(reranker, "load", None)
            if callable(load):
                load()

    def health(self) -> dict[str, Any]:
        models: dict[str, bool] = {}
        if self._embedder is not None:
            models["embedder"] = self._loaded(self._embedder)
        for provider, reranker in self._rerankers.items():
            if provider is not RerankProvider.NONE:
                models[f"reranker_{provider.value}"] = self._loaded(reranker)
        return {
            "products": len(self.products),
            "indexes_loaded": {"bm25": True, "dense": self._dense is not None},
            "models_loaded": models,
        }

    def stats(self) -> dict[str, Any]:
        s = self.settings
        return {
            "products": len(self.products),
            "brands": self._brands,
            "categories": self._categories,
            "subcategories": sorted({p.subcategory for p in self.products}),
            "in_stock": sum(1 for p in self.products if p.in_stock),
            "price_range": [
                min((p.price for p in self.products), default=0.0),
                max((p.price for p in self.products), default=0.0),
            ],
            "models": {
                "embedding": s.embedding_model,
                "local_reranker": s.local_rerank_model,
                "cohere_reranker": s.cohere_rerank_model,
            },
            "rerankers_available": sorted(p.value for p in self._rerankers),
            "query_expansion_available": self._expander is not None,
            "config": {
                "fusion_method": s.fusion_method,
                "rrf_k": s.rrf_k,
                "candidates_per_retriever": s.candidates_per_retriever,
                "rerank_provider": s.rerank_provider,
                "rerank_candidates": s.rerank_candidates,
                "bm25_stemming": s.bm25_stemming,
                "top_k": s.top_k,
                "max_top_k": s.max_top_k,
                "abstain_mode": s.abstain_mode,
                "abstain_thresholds": {
                    "local": s.abstain_threshold_local,
                    "cohere": s.abstain_threshold_cohere,
                },
                "parse_query_filters": s.parse_query_filters,
                "query_expansion": s.query_expansion,
                "query_expansion_model": s.query_expansion_model,
            },
        }

    # -- hits
    def _hit(
        self,
        product: Product,
        score: float,
        *,
        bm25_rank: int | None = None,
        dense_rank: int | None = None,
        explain: bool = False,
    ) -> SearchHit:
        return SearchHit(
            product_id=product.product_id,
            sku=product.sku,
            title=product.title,
            brand=product.brand,
            price=product.price,
            in_stock=product.in_stock,
            final_score=score,
            bm25_rank=bm25_rank,
            dense_rank=dense_rank,
            explanation=(
                Explanation(bm25_rank=bm25_rank, dense_rank=dense_rank) if explain else None
            ),
        )

    def _fused_hit(
        self,
        fc: FusedCandidate,
        explain: bool,
        *,
        rerank_score: float | None = None,
        rerank_rank: int | None = None,
    ) -> SearchHit:
        product = self._by_id[fc.product_id]
        reranked = rerank_score is not None
        return SearchHit(
            product_id=product.product_id,
            sku=product.sku,
            title=product.title,
            brand=product.brand,
            price=product.price,
            in_stock=product.in_stock,
            final_score=rerank_score if reranked else fc.score,
            bm25_rank=fc.bm25_rank,
            dense_rank=fc.dense_rank,
            fused_rank=fc.rank,
            rerank_score=rerank_score,
            explanation=(
                Explanation(
                    bm25_rank=fc.bm25_rank,
                    dense_rank=fc.dense_rank,
                    bm25_rrf_contribution=fc.bm25_contribution,
                    dense_rrf_contribution=fc.dense_contribution,
                    fused_rank=fc.rank,
                    rerank_score=rerank_score,
                    rerank_rank=rerank_rank,
                    rank_change=(fc.rank - rerank_rank) if rerank_rank is not None else None,
                )
                if explain
                else None
            ),
        )

    # -- mode / reranker resolution
    def _check_mode(self, mode: SearchMode) -> None:
        if mode in _NEEDS_DENSE and (self._embedder is None or self._dense is None):
            raise ModeNotAvailableError(
                f"Mode {mode.value!r} needs an embedder and a dense index, and none were loaded.",
                hint="run `uv run shopsearch index`",
            )

    def _provider(self, request: SearchRequest) -> RerankProvider:
        provider = request.reranker or RerankProvider(self.settings.rerank_provider)
        if provider not in self._rerankers:
            if provider is RerankProvider.COHERE:
                raise CohereKeyMissingError(
                    "The Cohere reranker needs COHERE_API_KEY, which is not set.",
                    hint="add COHERE_API_KEY to .env, or use --reranker local / none",
                )
            raise ModeNotAvailableError(f"Reranker {provider.value!r} is not loaded.")
        return provider

    def _expansion_mode(self, request: SearchRequest) -> ExpansionMode:
        mode = request.expansion or ExpansionMode(self.settings.query_expansion)
        if mode is not ExpansionMode.OFF and self._expander is None:
            raise AnthropicKeyMissingError(
                "Query expansion needs ANTHROPIC_API_KEY, which is not set.",
                hint="add ANTHROPIC_API_KEY to .env, or use --expand off",
            )
        return mode

    def _abstain_threshold(self, provider: RerankProvider) -> float | None:
        return {
            RerankProvider.LOCAL: self.settings.abstain_threshold_local,
            RerankProvider.COHERE: self.settings.abstain_threshold_cohere,
        }.get(provider)

    @staticmethod
    def _merge_query_filters(
        explicit: SearchFilters, found: QueryFilters
    ) -> tuple[SearchFilters, SearchFilters | None, list[str]]:
        """Apply constraints read from the query text; explicit parameters win (D-027)."""
        notices: list[str] = []
        applied: dict[str, Any] = {}
        for name in ("min_price", "max_price", "in_stock"):
            value = getattr(found, name)
            if value is None:
                continue
            if getattr(explicit, name) is not None:
                notices.append(f"{name} from the query text ignored: the {name} filter is set")
                continue
            applied[name] = value
        if not applied:
            return explicit, None, notices
        try:
            merged = explicit.model_copy(update=applied)
            SearchFilters.model_validate(merged.model_dump())  # min_price <= max_price
        except ValidationError:
            notices.append("price from the query text conflicts with the price filters; ignored")
            return explicit, None, notices
        described = {
            "min_price": "price ≥ ${:g}",
            "max_price": "price ≤ ${:g}",
            "in_stock": "in stock",
        }
        parts = [described[k].format(v) if k != "in_stock" else described[k]
                 for k, v in applied.items()]  # fmt: skip
        notices.append("filters from your query: " + ", ".join(parts))
        return merged, SearchFilters(**applied), notices

    def compare(self, query: str, *, top_k: int = 5) -> list[CompareColumn]:
        """Run every mode on the same query (the `compare` demo command)."""
        columns = []
        for mode in COMPARE_MODES:
            try:
                result = self.search(SearchRequest(query=query, mode=mode, top_k=top_k))
                columns.append(CompareColumn(mode, result, None))
            except (ModeNotAvailableError, CohereKeyMissingError) as exc:
                columns.append(CompareColumn(mode, None, exc.message))
        return columns

    # -- reranking with a time limit and graceful fallback
    def _run_with_timeout(
        self, reranker: Reranker, query: str, products: list[Product]
    ) -> list[float]:
        load = getattr(reranker, "load", None)
        if callable(load):
            load()  # model download/load is outside the per-query time limit
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rerank")
        future = self._executor.submit(reranker.rerank, query, products)
        scores = future.result(timeout=self.settings.rerank_timeout_s)
        if len(scores) != len(products):
            raise RerankerError(
                f"reranker returned {len(scores)} scores for {len(products)} documents"
            )
        return scores

    def _rerank(
        self, provider: RerankProvider, query: str, fused: list[FusedCandidate], top_k: int,
        explain: bool,
    ) -> _RerankOutcome:  # fmt: skip
        fallback = [self._fused_hit(fc, explain) for fc in fused[:top_k]]
        if provider is RerankProvider.NONE:
            return _RerankOutcome(fallback, False, "RERANK_PROVIDER=none: fused order kept")
        if not fused:
            return _RerankOutcome([], False, "nothing to rerank")
        reranker = self._rerankers[provider]
        head = fused[: self.settings.rerank_candidates]
        try:
            scores = self._run_with_timeout(
                reranker, query, [self._by_id[fc.product_id] for fc in head]
            )
        except FutureTimeout:
            reason = (
                f"{provider.value} reranker timed out after {self.settings.rerank_timeout_s:g}s"
            )
            return _RerankOutcome(fallback, False, reason)
        except Exception as exc:  # any reranker failure: keep the fused order (SPEC §10)
            message = exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
            return _RerankOutcome(fallback, False, f"{provider.value} reranker failed: {message}")
        order = sorted(range(len(head)), key=lambda i: (-scores[i], head[i].rank))
        hits = [
            self._fused_hit(head[i], explain, rerank_score=scores[i], rerank_rank=new_rank)
            for new_rank, i in enumerate(order, start=1)
        ]
        hits += [self._fused_hit(fc, explain) for fc in fused[len(head) :]]  # beyond the head
        return _RerankOutcome(hits[:top_k], True, None)

    # -- search
    def _expand(
        self, mode: ExpansionMode, text: str, has_digits: bool, notices: list[str]
    ) -> Expansion | None:
        """LLM query expansion (D-025); any failure means: search without it."""
        if mode is ExpansionMode.OFF or self._expander is None:
            return None
        if has_digits:
            notices.append(
                "query expansion skipped: the query has numbers (model numbers, sizes), "
                "which keyword search handles exactly"
            )
            return None
        try:
            return self._expander.expand(text)
        except Exception as exc:  # never fail a search because of expansion
            message = exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
            notices.append(f"query expansion failed, searched without it: {message}")
            return None

    def search(self, request: SearchRequest) -> SearchResult:
        started = time.perf_counter()
        mode = request.mode
        self._check_mode(mode)
        provider = self._provider(request) if mode is SearchMode.HYBRID_RERANK else None
        expansion_mode = self._expansion_mode(request) if mode in _FUSED else ExpansionMode.OFF
        top_k = request.top_k or self.settings.top_k
        if top_k > self.settings.max_top_k:
            raise InvalidTopKError(
                f"top_k {top_k} exceeds MAX_TOP_K {self.settings.max_top_k}.",
                hint=f"use --top-k {self.settings.max_top_k} or less",
            )
        analysis = self._analyzer.analyze(request.query)
        filters = validate_filters(request.filters, self._brands, self._categories)
        notices: list[str] = []
        if request.reranker is not None and mode is not SearchMode.HYBRID_RERANK:
            notices.append(f"--reranker is ignored in {mode.value} mode")
        if request.expansion not in (None, ExpansionMode.OFF) and mode not in _FUSED:
            notices.append(f"--expand is ignored in {mode.value} mode")
        query_filters: SearchFilters | None = None
        if analysis.query_filters is not None:
            filters, query_filters, filter_notices = self._merge_query_filters(
                filters, analysis.query_filters
            )
            notices.extend(filter_notices)
        latency = {"analyze": _ms(started)}

        # Exact-SKU fast path: no retrieval, no embedding, no rerank.
        if analysis.sku is not None:
            product = self._by_sku.get(analysis.sku)
            if product is not None:
                sku_hits = []
                if product_matches(product, filters):
                    sku_hits = [self._hit(product, 1.0, explain=request.explain)]
                else:
                    notices.append(f"SKU {analysis.sku} exists but is excluded by your filters")
                return SearchResult(
                    hits=sku_hits,
                    mode=mode,
                    match_type=MatchType.EXACT_SKU,
                    notices=notices,
                    stage_latency_ms=StageLatency(**latency),
                    total_ms=_ms(started),
                )
            notices.append(f"SKU {analysis.sku} not found, showing similar results")

        limit = self.settings.candidates_per_retriever
        hits: list[SearchHit] = []
        reranked = False
        weak = False
        skipped_reason: str | None = None
        expansions: list[str] = []
        if not analysis.bm25_tokens:
            # nothing searchable: an embedding of "the and of" would return arbitrary products
            notices.append("query has no searchable terms (only stopwords)")
        else:
            text = analysis.text
            stage = time.perf_counter()
            expansion = self._expand(expansion_mode, text, analysis.has_digits, notices)
            if expansion_mode is not ExpansionMode.OFF:
                latency["expand"] = _ms(stage)
            paraphrases: tuple[str, ...] = ()
            hypothetical: str | None = None
            if expansion is not None:
                if expansion_mode in (ExpansionMode.MULTI_QUERY, ExpansionMode.BOTH):
                    paraphrases = expansion.paraphrases
                if expansion_mode in (ExpansionMode.HYDE, ExpansionMode.BOTH):
                    hypothetical = expansion.hypothetical
                expansions = [*paraphrases, *([hypothetical] if hypothetical else [])]

            lexical: list[Candidate] = []
            semantic: list[Candidate] = []
            extra: list[tuple[ListKind, list[Candidate]]] = []
            if mode is not SearchMode.DENSE:
                stage = time.perf_counter()
                lexical = self._lexical.retrieve(analysis.bm25_tokens, filters, limit)
                for paraphrase in paraphrases:
                    tokens = self._analyzer.bm25_tokens_for(paraphrase)
                    if tokens:
                        extra.append(("bm25", self._lexical.retrieve(tokens, filters, limit)))
                latency["bm25"] = _ms(stage)
            if mode is not SearchMode.BM25:
                embedder, dense = self._embedder, self._dense
                if embedder is None or dense is None:  # pragma: no cover - _check_mode guards
                    raise ModeNotAvailableError("dense components missing")
                stage = time.perf_counter()
                vectors = [embedder.embed_query(text)]
                vectors += [embedder.embed_query(p) for p in paraphrases]
                if hypothetical:  # HyDE: embed the ideal product as a document (no query prefix)
                    vectors += embedder.embed_documents([hypothetical])
                latency["embed"] = _ms(stage)
                stage = time.perf_counter()
                semantic = dense.retrieve(vectors[0], filters, limit)
                extra += [("dense", dense.retrieve(v, filters, limit)) for v in vectors[1:]]
                latency["dense"] = _ms(stage)

            if mode is SearchMode.BM25:
                hits = [
                    self._hit(self._by_id[c.product_id], c.score, bm25_rank=c.rank,
                              explain=request.explain)
                    for c in lexical[:top_k]
                ]  # fmt: skip
            elif mode is SearchMode.DENSE:
                hits = [
                    self._hit(self._by_id[c.product_id], c.score, dense_rank=c.rank,
                              explain=request.explain)
                    for c in semantic[:top_k]
                ]  # fmt: skip
            else:  # HYBRID / HYBRID_RERANK
                stage = time.perf_counter()
                if extra:  # expansion: RRF over every list, whatever FUSION_METHOD says
                    fused = rrf_lists(
                        [("bm25", lexical), ("dense", semantic), *extra], k=self.settings.rrf_k
                    )
                else:
                    fused = fuse(
                        self.settings.fusion_method,
                        lexical,
                        semantic,
                        rrf_k=self.settings.rrf_k,
                        weight_bm25=self.settings.rrf_weight_bm25,
                        weight_dense=self.settings.rrf_weight_dense,
                        alpha=self.settings.convex_alpha,
                    )
                latency["fusion"] = _ms(stage)
                any_lexical = bool(lexical) or any(c for k, c in extra if k == "bm25")
                if not any_lexical and semantic:
                    notices.append("BM25 found no lexical match; fused list is dense results only")
                if lexical and not semantic:
                    notices.append("dense search returned nothing; fused list is BM25 results only")
                if provider is None:
                    hits = [self._fused_hit(fc, request.explain) for fc in fused[:top_k]]
                else:
                    stage = time.perf_counter()
                    outcome = self._rerank(provider, text, fused, top_k, request.explain)
                    latency["rerank"] = _ms(stage)
                    hits, reranked, skipped_reason = outcome.hits, outcome.reranked, outcome.reason
                    if not reranked and provider is not RerankProvider.NONE and fused:
                        notices.append(f"showing fused order: {skipped_reason}")
                    weak = self._abstain(provider, hits, reranked, notices)
                    if weak and self.settings.abstain_mode == "hide":
                        hits = []
        if not hits and not weak:
            notices.append("no matching products")
        return SearchResult(
            hits=hits,
            mode=mode,
            match_type=MatchType.SEARCH,
            corrections=analysis.corrections,
            notices=notices,
            reranked=reranked,
            reranker=provider.value if provider is not None else None,
            rerank_skipped_reason=skipped_reason,
            weak_match=weak,
            query_filters=query_filters,
            expansions=expansions,
            stage_latency_ms=StageLatency(**latency),
            total_ms=_ms(started),
        )

    def _abstain(
        self, provider: RerankProvider, hits: list[SearchHit], reranked: bool, notices: list[str]
    ) -> bool:
        """Is the best rerank score below the dev-tuned threshold? (D-026)"""
        if self.settings.abstain_mode == "off" or not reranked or not hits:
            return False
        threshold = self._abstain_threshold(provider)
        top = hits[0].rerank_score
        if threshold is None or top is None or top >= threshold:
            return False
        if self.settings.abstain_mode == "hide":
            notices.append("no good match found: the best result scored below the threshold")
        else:
            notices.append(
                "no strong match: the best result scored below the threshold, so these "
                "results may not be what you are looking for"
            )
        return True


# ------------------------------------------------------------------ facades for cli.py / api.py
def build_request(
    query: str,
    *,
    mode: SearchMode = SearchMode.HYBRID_RERANK,
    reranker: RerankProvider | None = None,
    brand: str | None = None,
    category: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    in_stock: bool | None = None,
    min_rating: float | None = None,
    top_k: int | None = None,
    explain: bool = False,
    expansion: ExpansionMode | None = None,
) -> SearchRequest:
    """Validate raw parameters into a SearchRequest, with specific user errors."""
    try:
        filters = SearchFilters(
            brand=brand,
            category=category,
            min_price=min_price,
            max_price=max_price,
            in_stock=in_stock,
            min_rating=min_rating,
        )
    except ValidationError as exc:
        messages = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'filters'}: {e['msg']}" for e in exc.errors()
        )
        raise InvalidFilterError(f"Invalid filters: {messages}") from None
    if top_k is not None and top_k < 1:
        raise InvalidTopKError(f"top_k must be >= 1 (got {top_k}).")
    return SearchRequest(
        query=query, mode=mode, filters=filters, top_k=top_k, reranker=reranker,
        expansion=expansion, explain=explain,
    )  # fmt: skip


def open_search_service(settings: Settings) -> SearchService:
    """Load catalog + indexes and wire concrete components (via factory.py)."""
    # imported lazily: factory imports this module for SearchService
    from shopsearch.factory import create_search_service

    return create_search_service(settings)


def build_search_index(settings: Settings, *, rebuild: bool = False) -> IndexReport:
    """Build the BM25 corpus and the dense Qdrant collection (each only if stale)."""
    from shopsearch.factory import run_index  # lazy: factory imports this module

    return run_index(settings, rebuild=rebuild)


@dataclass(frozen=True)
class GenerateReport:
    catalog_path: Path
    golden_path: Path
    size: int
    seed: int
    catalog_sha256: str
    golden_sha256: str
    brands: int
    products_by_category: dict[str, int]
    queries_by_type: dict[str, dict[str, int]]  # query_type -> {"dev": n, "test": n}
    skipped_queries: list[str]


def generate_data(
    settings: Settings, *, size: int | None = None, seed: int | None = None
) -> GenerateReport:
    """Generate the catalog and golden queries and write both JSONL files."""
    size = settings.catalog_size if size is None else size
    seed = settings.catalog_seed if seed is None else seed
    products = generate_catalog(size, seed)
    handwritten = load_handwritten(settings.golden_handwritten_path)
    golden = generate_golden(products, seed, handwritten)

    catalog_sha = write_jsonl(settings.catalog_path, products)
    golden_sha = write_jsonl(settings.golden_path, golden.queries)

    return GenerateReport(
        catalog_path=settings.catalog_path,
        golden_path=settings.golden_path,
        size=size,
        seed=seed,
        catalog_sha256=catalog_sha,
        golden_sha256=golden_sha,
        brands=len({p.brand for p in products}),
        products_by_category=dict(sorted(Counter(p.category for p in products).items())),
        queries_by_type=split_counts(golden.queries),
        skipped_queries=golden.skipped,
    )


@dataclass(frozen=True)
class EvalSummary:
    split: str
    runs: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    final_config: dict[str, Any] | None
    written: list[Path]
    cohere_api_calls: int
    kind: str = "golden"  # golden | shipped | expansion | probes
    expansion_api_calls: int = 0
    expansion_decision: dict[str, Any] | None = None


EVAL_SERVICE_TIMEOUT_S = 900.0  # throttled Cohere waits happen inside rerank(); see D-023


def run_evaluation(
    settings: Settings,
    *,
    split: str,
    compare: bool,
    rerankers: Sequence[RerankProvider] | None = None,
    cohere_rpm: float = 9.0,
    out_dir: Path = Path("docs/eval"),
    progress: Callable[[str], None] = lambda _: None,
    config: str = "final",
    expansion_study: bool = False,
    probes: bool = False,
) -> EvalSummary:
    """dev + --compare: ablations and final-config selection. test: frozen config, once.

    Post-review additions (D-025, D-028, D-029), none of which changes final_config.json:
    * ``split="test", config="shipped"``: the shipped defaults end to end, as post-hoc rows;
    * ``split="dev", expansion_study=True``: LLM query expansion off vs each mode, dev only;
    * ``probes=True``: the probe set (zero-result, negation, price-in-text queries).
    """
    from shopsearch.evaluation import results as res  # lazy: keeps CLI start-up light
    from shopsearch.evaluation.run_eval import (
        EXPANSION_MODES,
        evaluate_dev,
        evaluate_test,
        main_specs,
        run_spec,
    )
    from shopsearch.factory import EvalWorkbench

    has_key = bool(settings.cohere_api_key and settings.cohere_api_key.get_secret_value())
    providers = list(rerankers) if rerankers is not None else (
        [RerankProvider.LOCAL] + ([RerankProvider.COHERE] if has_key else [])
    )  # fmt: skip
    if RerankProvider.COHERE in providers and not has_key:
        raise CohereKeyMissingError(
            "Cohere evaluation needs COHERE_API_KEY.", hint="omit --reranker cohere"
        )
    providers = [p for p in providers if p is not RerankProvider.NONE]

    workbench = EvalWorkbench(settings, rerankers=providers, cohere_rpm=cohere_rpm)
    try:
        product_ids = {p.product_id for p in workbench.products}
        golden = [q for q in load_golden(settings.golden_path, product_ids) if q.split == split]
        golden_sha = file_sha256(settings.golden_path)
        meta = res.metadata(settings, workbench.catalog_sha, golden_sha)
        # ranking metrics never depend on abstention (zero-result scoring reads the raw scores)
        base = settings.model_copy(
            update={"rerank_timeout_s": EVAL_SERVICE_TIMEOUT_S, "abstain_mode": "off"}
        )
        calls_before = workbench.cohere_api_calls()

        def spent() -> tuple[int, int]:
            return (workbench.cohere_api_calls() - calls_before, workbench.expansion_api_calls())

        if probes:
            from shopsearch.data.probes import load_probes
            from shopsearch.evaluation.probe_eval import evaluate_probes

            probe_set = load_probes(workbench.products, settings.probes_path)
            expansion = res.chosen_expansion(out_dir) if workbench.has_expander else None
            progress(f"{len(probe_set)} probes; rerankers: {[p.value for p in providers]}")
            probe_runs = evaluate_probes(
                workbench, base, probe_set, workbench.products, providers,
                expansion=expansion, progress=progress,
            )  # fmt: skip
            written = [res.write_probes(out_dir, probe_runs, meta)]
            cohere, expand = spent()
            return EvalSummary("probes", probe_runs, [], None, written, cohere, "probes", expand)
        if expansion_study:
            from shopsearch.evaluation.run_eval import evaluate_expansion_dev

            if split != "dev":
                raise EvalConfigMismatchError(
                    "The query expansion study runs on dev only.", hint="use --split dev"
                )
            if not workbench.has_expander:
                raise AnthropicKeyMissingError(
                    "The query expansion study needs ANTHROPIC_API_KEY.",
                    hint="add ANTHROPIC_API_KEY to .env",
                )
            progress(f"{len(golden)} dev queries; query expansion off vs {EXPANSION_MODES}")
            study_outcome = evaluate_expansion_dev(workbench, base, golden, progress=progress)
            written = [res.write_expansion(out_dir, study_outcome, meta)]
            study = res.read_results(out_dir, res.EXPANSION_FILE) or {}
            cohere, expand = spent()
            return EvalSummary("dev", study.get("runs", []), [], None, written, cohere,
                               "expansion", expand, study.get("decision"))  # fmt: skip
        if split == "test" and config == "shipped":
            from shopsearch.evaluation.run_eval import shipped_specs

            final = res.read_final_config(out_dir, workbench.catalog_sha, golden_sha)
            expansion = res.chosen_expansion(out_dir)
            if expansion is not None and not workbench.has_expander:
                progress(f"dev chose query expansion {expansion!r}, but no ANTHROPIC_API_KEY: "
                         "skipping those rows")  # fmt: skip
                expansion = None
            progress(f"{len(golden)} test queries; shipped defaults (post-hoc)")
            runs = [run_spec(workbench, base, spec, golden, progress=progress)
                    for spec in shipped_specs(providers, expansion)]  # fmt: skip
            written = [res.write_shipped(out_dir, runs, final.get("thresholds", {}), meta,
                                         expansion)]  # fmt: skip
            shipped = res.read_results(out_dir, res.SHIPPED_FILE) or {}
            cohere, expand = spent()
            return EvalSummary("test", shipped.get("runs", []), [], final, written, cohere,
                               "shipped", expand)  # fmt: skip
        progress(f"{len(golden)} {split} queries; rerankers: {[p.value for p in providers]}")

        if split == "dev" and compare:
            outcome = evaluate_dev(workbench, base, golden, providers, progress=progress)
            written = res.write_dev(out_dir, outcome, meta)
            dev = res.read_results(out_dir, res.DEV_FILE) or {}
            return EvalSummary(
                split, dev.get("runs", []) + dev.get("final_runs", []), dev.get("decisions", []),
                dev.get("final_config"), written, workbench.cohere_api_calls() - calls_before,
            )  # fmt: skip
        if split == "test":
            final = res.read_final_config(out_dir, workbench.catalog_sha, golden_sha)
            runs = evaluate_test(
                workbench, base, golden, providers, final["overrides"], progress=progress
            )
            written = [res.write_test(out_dir, runs, final, meta)]
            test = res.read_results(out_dir, res.TEST_FILE) or {}
            return EvalSummary(split, test.get("runs", []), [], final, written,
                               workbench.cohere_api_calls() - calls_before)  # fmt: skip
        # dev without --compare: the current settings, main modes only, nothing written
        from shopsearch.evaluation.run_eval import run_to_json

        run_dicts = [
            run_to_json(run_spec(workbench, base, spec, golden, progress=progress))
            for spec in main_specs({}, providers)
        ]
        return EvalSummary(
            split, run_dicts, [], None, [], workbench.cohere_api_calls() - calls_before
        )
    finally:
        workbench.close()


def write_eval_report(
    out_dir: Path = Path("docs/eval"), report: Path = Path("docs/EVALUATION.md")
) -> Path:
    from shopsearch.evaluation import report as rep
    from shopsearch.evaluation import results as res

    dev = res.read_results(out_dir, res.DEV_FILE)
    test = res.read_results(out_dir, res.TEST_FILE)
    shipped = res.read_results(out_dir, res.SHIPPED_FILE)
    expansion = res.read_results(out_dir, res.EXPANSION_FILE)
    probes = res.read_results(out_dir, res.PROBES_FILE)
    rep.update_report(report, rep.render(dev, test, shipped, expansion, probes))
    return report


def index_manifest(settings: Settings) -> dict[str, Any] | None:
    from shopsearch.indexing import read_manifest

    return read_manifest(settings.index_dir)


def evaluation_summary(out_dir: Path = Path("docs/eval")) -> dict[str, Any] | None:
    """Compact view of the saved test results (for the demo page's Results tab)."""
    from shopsearch.evaluation import results as res
    from shopsearch.evaluation.metrics import bootstrap_ci
    from shopsearch.evaluation.report import config_label

    test = res.read_results(out_dir, res.TEST_FILE)
    if test is None:
        return None

    def runs(data: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for r in data["runs"]:
            ndcgs = [q["ndcg@10"] for q in r.get("per_query", []) if "ndcg@10" in q]
            out.append({
                "name": r["name"], "config": config_label(r, data.get("settings", {})),
                "overall": r["overall"], "ndcg_ci": list(bootstrap_ci(ndcgs)),
                "per_type": r["per_type"], "zero_result": r.get("zero_result"),
                "latency_ms": r["latency_ms"],
            })  # fmt: skip
        return out

    shipped = res.read_results(out_dir, res.SHIPPED_FILE)
    return {
        "created": test["created"],
        "final_config": test["final_config"],
        "runs": runs(test),
        "shipped": (
            {"created": shipped["created"], "runs": runs(shipped)} if shipped is not None else None
        ),
    }


def check_golden_set(settings: Settings) -> GoldenCheckReport:
    """Validate hand-written + generated golden queries against the catalog on disk."""
    products = load_catalog(settings.catalog_path)
    handwritten, problems = parse_handwritten(settings.golden_handwritten_path)
    drafts = golden_drafts(products, settings.catalog_seed, handwritten)
    return check_golden(products, drafts, problems, stemming=settings.bm25_stemming)


def check_probe_set(settings: Settings) -> ProbeCheck:
    """Validate the probe set against the catalog and the golden queries (D-028)."""
    from shopsearch.data.probes import check_probes

    products = load_catalog(settings.catalog_path)
    product_ids = {p.product_id for p in products}
    golden = [q.query for q in load_golden(settings.golden_path, product_ids)]
    return check_probes(products, settings.probes_path, golden)
