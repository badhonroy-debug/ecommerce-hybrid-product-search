"""The single entry point used by cli.py and api.py (docs/DECISIONS.md D-006, D-018).

`SearchService` orchestrates one search and depends only on the Protocols in interfaces.py
(plus the cheap QueryAnalyzer). Concrete retrievers are built in factory.py. This module also
exposes thin functions for generate / golden check / index / opening a service.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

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
from shopsearch.data.loader import load_catalog, write_jsonl
from shopsearch.errors import InvalidFilterError, InvalidTopKError, ModeNotAvailableError
from shopsearch.indexing import IndexReport
from shopsearch.interfaces import Candidate, DenseRetriever, Embedder, LexicalRetriever
from shopsearch.models import (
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
from shopsearch.retrieval.fusion import FusedCandidate, fuse
from shopsearch.text.query_analyzer import QueryAnalyzer

# Modes this build can serve; the others arrive in later phases (SPEC §18).
AVAILABLE_MODES: dict[SearchMode, str | None] = {
    SearchMode.BM25: None,
    SearchMode.DENSE: None,
    SearchMode.HYBRID: None,
    SearchMode.HYBRID_RERANK: "phase 6",
}
COMPARE_MODES = (SearchMode.BM25, SearchMode.DENSE, SearchMode.HYBRID, SearchMode.HYBRID_RERANK)


@dataclass(frozen=True)
class CompareColumn:
    mode: SearchMode
    result: SearchResult | None
    unavailable: str | None  # why this mode could not run (e.g. arrives in a later phase)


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
    ) -> None:
        self.settings = settings
        self.products = list(products)
        self._by_id = {p.product_id: p for p in self.products}
        self._by_sku = {p.sku: p for p in self.products}
        self._brands = sorted({p.brand for p in self.products})
        self._categories = sorted({p.category for p in self.products})
        self._analyzer = analyzer
        self._lexical = lexical
        self._embedder = embedder
        self._dense = dense

    # -- lifecycle (the local Qdrant client holds a file lock)
    def close(self) -> None:
        for component in (self._dense, self._embedder, self._lexical):
            close = getattr(component, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> SearchService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def product(self, product_id: str) -> Product | None:
        return self._by_id.get(product_id)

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

    def _fused_hit(self, fc: FusedCandidate, explain: bool) -> SearchHit:
        product = self._by_id[fc.product_id]
        return SearchHit(
            product_id=product.product_id,
            sku=product.sku,
            title=product.title,
            brand=product.brand,
            price=product.price,
            in_stock=product.in_stock,
            final_score=fc.score,
            bm25_rank=fc.bm25_rank,
            dense_rank=fc.dense_rank,
            fused_rank=fc.rank,
            explanation=(
                Explanation(
                    bm25_rank=fc.bm25_rank,
                    dense_rank=fc.dense_rank,
                    bm25_rrf_contribution=fc.bm25_contribution,
                    dense_rrf_contribution=fc.dense_contribution,
                    fused_rank=fc.rank,
                )
                if explain
                else None
            ),
        )

    def _check_mode(self, mode: SearchMode) -> None:
        phase = AVAILABLE_MODES[mode]
        if phase is not None:
            raise ModeNotAvailableError(
                f"Mode {mode.value!r} is not implemented yet (arrives in {phase}).",
                hint="use --mode bm25, dense or hybrid",
            )
        needs_dense = mode in (SearchMode.DENSE, SearchMode.HYBRID)
        if needs_dense and (self._embedder is None or self._dense is None):
            raise ModeNotAvailableError(
                f"Mode {mode.value!r} needs an embedder and a dense index, and none were loaded.",
                hint="run `uv run shopsearch index`",
            )

    def compare(self, query: str, *, top_k: int = 5) -> list[CompareColumn]:
        """Run every mode on the same query (the `compare` demo command)."""
        columns = []
        for mode in COMPARE_MODES:
            try:
                result = self.search(SearchRequest(query=query, mode=mode, top_k=top_k))
                columns.append(CompareColumn(mode, result, None))
            except ModeNotAvailableError as exc:
                columns.append(CompareColumn(mode, None, exc.message))
        return columns

    def search(self, request: SearchRequest) -> SearchResult:
        started = time.perf_counter()
        self._check_mode(request.mode)
        top_k = request.top_k or self.settings.top_k
        if top_k > self.settings.max_top_k:
            raise InvalidTopKError(
                f"top_k {top_k} exceeds MAX_TOP_K {self.settings.max_top_k}.",
                hint=f"use --top-k {self.settings.max_top_k} or less",
            )
        analysis = self._analyzer.analyze(request.query)
        filters = validate_filters(request.filters, self._brands, self._categories)
        notices: list[str] = []
        if request.reranker is not None and request.mode is not SearchMode.HYBRID_RERANK:
            notices.append(f"--reranker is ignored in {request.mode.value} mode")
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
                    mode=request.mode,
                    match_type=MatchType.EXACT_SKU,
                    notices=notices,
                    stage_latency_ms=StageLatency(**latency),
                    total_ms=_ms(started),
                )
            notices.append(f"SKU {analysis.sku} not found, showing similar results")

        limit = self.settings.candidates_per_retriever
        hits: list[SearchHit] = []
        if not analysis.bm25_tokens:
            # nothing searchable: an embedding of "the and of" would return arbitrary products
            notices.append("query has no searchable terms (only stopwords)")
        else:
            mode = request.mode
            lexical: list[Candidate] = []
            semantic: list[Candidate] = []
            if mode in (SearchMode.BM25, SearchMode.HYBRID):
                stage = time.perf_counter()
                lexical = self._lexical.retrieve(analysis.bm25_tokens, filters, limit)
                latency["bm25"] = _ms(stage)
            if mode in (SearchMode.DENSE, SearchMode.HYBRID):
                embedder, dense = self._embedder, self._dense
                if embedder is None or dense is None:  # pragma: no cover - _check_mode guards
                    raise ModeNotAvailableError("dense components missing")
                stage = time.perf_counter()
                vector = embedder.embed_query(analysis.cleaned)
                latency["embed"] = _ms(stage)
                stage = time.perf_counter()
                semantic = dense.retrieve(vector, filters, limit)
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
            else:  # HYBRID
                stage = time.perf_counter()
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
                hits = [self._fused_hit(fc, request.explain) for fc in fused[:top_k]]
                if not lexical and semantic:
                    notices.append("BM25 found no lexical match; hybrid shows dense results only")
                if lexical and not semantic:
                    notices.append("dense search returned nothing; hybrid shows BM25 results only")
        if not hits:
            notices.append("no matching products")
        return SearchResult(
            hits=hits,
            mode=request.mode,
            match_type=MatchType.SEARCH,
            corrections=analysis.corrections,
            notices=notices,
            stage_latency_ms=StageLatency(**latency),
            total_ms=_ms(started),
        )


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
        query=query, mode=mode, filters=filters, top_k=top_k, reranker=reranker, explain=explain
    )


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


def check_golden_set(settings: Settings) -> GoldenCheckReport:
    """Validate hand-written + generated golden queries against the catalog on disk."""
    products = load_catalog(settings.catalog_path)
    handwritten, problems = parse_handwritten(settings.golden_handwritten_path)
    drafts = golden_drafts(products, settings.catalog_seed, handwritten)
    return check_golden(products, drafts, problems, stemming=settings.bm25_stemming)
