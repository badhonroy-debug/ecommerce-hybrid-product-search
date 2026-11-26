"""Evaluation runner (SPEC §14; docs/DECISIONS.md D-007, D-008, D-023).

* dev split: main modes + one-at-a-time ablations; a fixed rule picks the final configuration
  and the zero-result thresholds (per reranker). Written to final_config.json.
* test split: the main modes, once, with the frozen final configuration. No tuning.

Every run requests the top 50 per query, so Recall@50 measures candidate generation
(per retriever and fused) and the other metrics use the top 10. Services come from a
``ServiceSource`` (built in factory.py); this module constructs no concrete components.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from typing import Any, Protocol

from shopsearch.config import Settings
from shopsearch.evaluation.metrics import METRICS, mean, percentile, score_query
from shopsearch.models import (
    ZERO_RESULT_TYPES,
    ExpansionMode,
    GoldenQuery,
    MatchType,
    QueryType,
    RerankProvider,
    SearchFilters,
    SearchMode,
    SearchRequest,
)
from shopsearch.service import SearchService

EVAL_TOP_K = 50
SELECTION_METRIC = "ndcg@10"
SELECTION_MIN_GAIN = 0.005  # a knob changes only if dev NDCG@10 improves by more than this
STAGES = ("analyze", "expand", "bm25", "embed", "dense", "fusion", "rerank")
EXPANSION_MODES = ("multi_query", "hyde", "both")
# identifier queries must not get worse when expansion is on (the review's guard, D-025)
EXPANSION_GUARD_TYPES = ("exact_sku", "partial_model")


class ServiceSource(Protocol):
    @property
    def has_cohere(self) -> bool: ...

    def service(self, settings: Settings) -> SearchService: ...

    def cohere_api_calls(self) -> int: ...


@dataclass(frozen=True)
class RunSpec:
    name: str
    mode: SearchMode
    overrides: dict[str, Any] = field(default_factory=dict)
    reranker: RerankProvider | None = None
    group: str = "main"  # "main" or the ablation knob


@dataclass
class QueryRecord:
    query_id: str
    query_type: str
    ranked: list[str]
    metrics: dict[str, float]  # empty for zero-result types
    top_rerank_score: float | None  # +inf for an exact-SKU match, None when there are no hits
    reranked: bool | None
    latency: dict[str, float]
    total_ms: float
    weak_match: bool = False
    expansions: list[str] = field(default_factory=list)


@dataclass
class RunResult:
    spec: RunSpec
    records: list[QueryRecord]
    api_calls: int
    seconds: float
    expansion_calls: int = 0

    @property
    def answerable(self) -> list[QueryRecord]:
        return [r for r in self.records if r.metrics]

    def overall(self) -> dict[str, float]:
        return {m: mean([r.metrics[m] for r in self.answerable]) for m in METRICS}

    def per_type(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for query_type in QueryType:
            rows = [r for r in self.answerable if r.query_type == query_type.value]
            if rows:
                out[query_type.value] = {m: mean([r.metrics[m] for r in rows]) for m in METRICS}
                out[query_type.value]["n"] = float(len(rows))
        return out

    def not_reranked(self) -> int:
        return sum(1 for r in self.records if r.reranked is False)

    def latency(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for stage in STAGES:
            values = [
                r.latency.get(stage, 0.0) for r in self.records if r.latency.get(stage, 0.0) > 0
            ]
            if values:
                out[stage] = {"p50": percentile(values, 50), "p95": percentile(values, 95)}
        totals = [r.total_ms for r in self.records]
        out["total"] = {"p50": percentile(totals, 50), "p95": percentile(totals, 95)}
        return out


# ------------------------------------------------------------------ running
def _record(query: GoldenQuery, svc: SearchService, spec: RunSpec) -> QueryRecord:
    request = SearchRequest(
        query=query.query,
        mode=spec.mode,
        filters=query.filters or SearchFilters(),
        top_k=EVAL_TOP_K,
        reranker=spec.reranker,
    )
    result = svc.search(request)
    ranked = [h.product_id for h in result.hits]
    top: float | None = None
    if result.match_type is MatchType.EXACT_SKU and result.hits:
        top = math.inf
    elif result.hits and result.hits[0].rerank_score is not None:
        top = result.hits[0].rerank_score
    is_zero = query.query_type in ZERO_RESULT_TYPES
    return QueryRecord(
        query_id=query.query_id,
        query_type=query.query_type.value,
        ranked=ranked,
        metrics={} if is_zero else score_query(ranked, query.relevant),
        top_rerank_score=top,
        # only meaningful when a rerank was attempted: not for the exact-SKU fast path / no hits
        reranked=(
            result.reranked
            if spec.mode is SearchMode.HYBRID_RERANK
            and result.match_type is MatchType.SEARCH
            and result.hits
            else None
        ),
        latency=result.stage_latency_ms.model_dump(),
        total_ms=result.total_ms,
        weak_match=result.weak_match,
        expansions=list(result.expansions),
    )


def run_spec(
    source: ServiceSource,
    base: Settings,
    spec: RunSpec,
    queries: Sequence[GoldenQuery],
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> RunResult:
    settings = base.model_copy(update=spec.overrides)
    svc = source.service(settings)
    # warm up models outside the measurements; never spends a Cohere or Claude call
    off = ExpansionMode.OFF
    if spec.reranker is RerankProvider.COHERE:
        svc.search(
            SearchRequest(query="warm up query", mode=SearchMode.HYBRID, top_k=5, expansion=off)
        )
    else:
        svc.search(
            SearchRequest(query="warm up query", mode=spec.mode, top_k=5, reranker=spec.reranker,
                          expansion=off)
        )  # fmt: skip
    calls_before = source.cohere_api_calls()
    expansion_calls = getattr(source, "expansion_api_calls", lambda: 0)
    expansion_before = expansion_calls()
    started = time.perf_counter()
    records = []
    for i, query in enumerate(queries, start=1):
        records.append(_record(query, svc, spec))
        if i % 10 == 0 or i == len(queries):
            progress(f"{spec.name}: {i}/{len(queries)}")
    svc.close()
    return RunResult(spec, records, source.cohere_api_calls() - calls_before,
                     time.perf_counter() - started,
                     expansion_calls() - expansion_before)  # fmt: skip


# ------------------------------------------------------------------ zero-result thresholds (D-007)
@dataclass(frozen=True)
class ZeroScores:
    threshold: float
    zero_result_accuracy: float | None  # share of zero_result queries correctly "abstained"
    zero_result_hard_accuracy: float | None
    false_abstain_rate: float  # share of answerable queries whose top score fell below threshold
    balanced_accuracy: float


def _below(record: QueryRecord, threshold: float) -> bool:
    return record.top_rerank_score is None or record.top_rerank_score < threshold


def zero_scores(records: Sequence[QueryRecord], threshold: float) -> ZeroScores:
    def accuracy(kind: str) -> float | None:
        rows = [r for r in records if r.query_type == kind]
        return mean([1.0 if _below(r, threshold) else 0.0 for r in rows]) if rows else None

    zero = [r for r in records if not r.metrics]
    answerable = [r for r in records if r.metrics]
    zero_acc = mean([1.0 if _below(r, threshold) else 0.0 for r in zero]) if zero else 0.0
    false_abstain = (
        mean([1.0 if _below(r, threshold) else 0.0 for r in answerable]) if answerable else 0.0
    )
    return ZeroScores(
        threshold,
        accuracy(QueryType.ZERO_RESULT.value),
        accuracy(QueryType.ZERO_RESULT_HARD.value),
        false_abstain,
        (zero_acc + (1 - false_abstain)) / 2,
    )


def tune_threshold(records: Sequence[QueryRecord]) -> ZeroScores:
    """Pick the threshold maximizing balanced accuracy on dev (ties -> the lowest threshold)."""
    finite = [r.top_rerank_score for r in records if r.top_rerank_score is not None]
    scores = sorted({x for x in finite if math.isfinite(x)})
    if not scores:
        return zero_scores(records, 0.0)
    candidates = [scores[0] - 1e-6] + [(a + b) / 2 for a, b in pairwise(scores)]
    candidates.append(scores[-1] + 1e-6)
    best = max(candidates, key=lambda t: (zero_scores(records, t).balanced_accuracy, -t))
    return zero_scores(records, best)


# ------------------------------------------------------------------ plans
def main_specs(final: dict[str, Any], rerankers: Sequence[RerankProvider]) -> list[RunSpec]:
    specs = [
        RunSpec("bm25", SearchMode.BM25, dict(final)),
        RunSpec("dense", SearchMode.DENSE, dict(final)),
        RunSpec("hybrid_rrf", SearchMode.HYBRID, {**final, "fusion_method": "rrf"}),
        RunSpec("hybrid_convex", SearchMode.HYBRID, {**final, "fusion_method": "convex"}),
    ]
    for provider in rerankers:
        specs.append(
            RunSpec(
                f"hybrid_rerank_{provider.value}", SearchMode.HYBRID_RERANK, dict(final), provider
            )
        )
    return specs


@dataclass(frozen=True)
class Knob:
    name: str
    default: Any
    alternatives: tuple[Any, ...]
    deciding: str  # name of the main run whose dev NDCG@10 decides
    overrides: Callable[[Any], dict[str, Any]]
    also_modes: tuple[str, ...] = ()  # extra main runs to report for each alternative


def knobs(defaults: Settings, has_cohere: bool) -> list[Knob]:
    out = [
        Knob("fusion_method", "rrf", ("convex",), "hybrid_rrf", lambda v: {"fusion_method": v}),
        Knob(
            "bm25_stemming", False, (True,), "hybrid_rrf", lambda v: {"bm25_stemming": v}, ("bm25",)
        ),
        Knob(
            "bm25_boosts",
            (defaults.bm25_title_boost, defaults.bm25_brand_boost),
            ((1, 1),),
            "hybrid_rrf",
            lambda v: {"bm25_title_boost": v[0], "bm25_brand_boost": v[1]},
            ("bm25",),
        ),
        Knob("rrf_k", defaults.rrf_k, (20, 100), "hybrid_rrf", lambda v: {"rrf_k": v}),
        Knob(
            "embed_query_prefix",
            defaults.embed_query_prefix,
            ("",),
            "hybrid_rrf",
            lambda v: {"embed_query_prefix": v},
            ("dense",),
        ),
        Knob(
            "rerank_candidates",
            defaults.rerank_candidates,
            (10, 50),
            "hybrid_rerank_local",
            lambda v: {"rerank_candidates": v},
        ),
    ]
    if has_cohere:
        out.append(
            Knob("cohere_doc_format", "text", ("yaml",), "hybrid_rerank_cohere",
                 lambda v: {"cohere_doc_format": v})
        )  # fmt: skip
    return out


@dataclass
class KnobDecision:
    knob: str
    default: Any
    deciding_run: str
    default_score: float
    candidates: dict[str, float]  # repr(value) -> deciding-run dev NDCG@10
    chosen: Any
    reason: str


@dataclass
class DevOutcome:
    main: dict[str, RunResult]
    ablations: list[RunResult]
    decisions: list[KnobDecision]
    final_overrides: dict[str, Any]
    final_runs: dict[str, RunResult]
    thresholds: dict[str, ZeroScores]


def evaluate_dev(
    source: ServiceSource,
    base: Settings,
    queries: Sequence[GoldenQuery],
    rerankers: Sequence[RerankProvider],
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> DevOutcome:
    """Main modes with defaults, then one-at-a-time ablations, then the final-config choice."""
    main = {spec.name: run_spec(source, base, spec, queries, progress=progress)
            for spec in main_specs({}, rerankers)}  # fmt: skip
    ablations: list[RunResult] = []
    decisions: list[KnobDecision] = []
    final: dict[str, Any] = {}
    for knob in knobs(base, has_cohere=RerankProvider.COHERE in rerankers):
        if knob.deciding not in main:
            continue  # e.g. reranker excluded with --reranker
        default_score = main[knob.deciding].overall()[SELECTION_METRIC]
        candidates: dict[str, float] = {}
        for value in knob.alternatives:
            overrides = knob.overrides(value)
            if knob.name == "fusion_method":
                result = main["hybrid_convex"]  # already run as a main mode
            else:
                deciding = next(s for s in main_specs({}, rerankers) if s.name == knob.deciding)
                result = run_spec(
                    source, base,
                    RunSpec(f"{knob.deciding} [{knob.name}={value!r}]", deciding.mode,
                            {**deciding.overrides, **overrides}, deciding.reranker, knob.name),
                    queries, progress=progress,
                )  # fmt: skip
                ablations.append(result)
                for extra in knob.also_modes:
                    spec = next(s for s in main_specs({}, rerankers) if s.name == extra)
                    ablations.append(
                        run_spec(
                            source, base,
                            RunSpec(f"{extra} [{knob.name}={value!r}]", spec.mode,
                                    {**spec.overrides, **overrides}, spec.reranker, knob.name),
                            queries, progress=progress,
                        )
                    )  # fmt: skip
            candidates[repr(value)] = result.overall()[SELECTION_METRIC]
        best_value, best_score = max(
            ((v, candidates[repr(v)]) for v in knob.alternatives), key=lambda pair: pair[1]
        )
        gain = best_score - default_score
        if gain > SELECTION_MIN_GAIN:
            chosen, reason = best_value, f"dev {SELECTION_METRIC} +{gain:.4f} over the default"
            final.update(knob.overrides(best_value))
        else:
            chosen = knob.default
            reason = (
                f"no alternative beats the default by > {SELECTION_MIN_GAIN} (best {gain:+.4f})"
            )
        decisions.append(KnobDecision(knob.name, knob.default, knob.deciding, default_score,
                                      candidates, chosen, reason))  # fmt: skip

    # thresholds are tuned on dev runs that use the final configuration
    final_runs: dict[str, RunResult] = {}
    thresholds: dict[str, ZeroScores] = {}
    for spec in main_specs(final, rerankers):
        if spec.reranker is None:
            continue
        run = run_spec(source, base,
                       RunSpec(f"{spec.name} [final]", spec.mode, spec.overrides, spec.reranker,
                               "final"), queries, progress=progress)  # fmt: skip
        final_runs[spec.name] = run
        thresholds[spec.reranker.value] = tune_threshold(run.records)
    return DevOutcome(main, ablations, decisions, final, final_runs, thresholds)


def evaluate_test(
    source: ServiceSource,
    base: Settings,
    queries: Sequence[GoldenQuery],
    rerankers: Sequence[RerankProvider],
    final_overrides: dict[str, Any],
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> list[RunResult]:
    """The frozen final configuration on the test split, once. No tuning happens here."""
    return [run_spec(source, base, spec, queries, progress=progress)
            for spec in main_specs(final_overrides, rerankers)]  # fmt: skip


# ------------------------------------------------------------------ serialization
def _query_json(record: QueryRecord) -> dict[str, Any]:
    top = record.top_rerank_score
    return {
        "query_id": record.query_id,
        "type": record.query_type,
        "top3": record.ranked[:3],
        "top_rerank_score": None if top is None or math.isinf(top) else round(top, 4),
        **({"expansions": record.expansions} if record.expansions else {}),
        **{k: round(v, 4) for k, v in record.metrics.items()},
    }


def run_to_json(run: RunResult, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": run.spec.name,
        "group": run.spec.group,
        "mode": run.spec.mode.value,
        "reranker": run.spec.reranker.value if run.spec.reranker else None,
        "overrides": run.spec.overrides,
        "queries": len(run.records),
        "answerable": len(run.answerable),
        "cohere_api_calls": run.api_calls,
        "expansion_api_calls": run.expansion_calls,
        "not_reranked": run.not_reranked() if run.spec.mode is SearchMode.HYBRID_RERANK else None,
        "seconds": round(run.seconds, 2),
        "overall": run.overall(),
        "per_type": run.per_type(),
        "latency_ms": run.latency(),
        "per_query": [_query_json(r) for r in run.records],
    }
    if thresholds is not None and run.spec.reranker is not None:
        threshold = thresholds.get(run.spec.reranker.value)
        if threshold is not None:
            data["zero_result"] = asdict(zero_scores(run.records, threshold))
    return data


# ------------------------------------------------------------------ post-review additions (D-029)
def shipped_specs(
    rerankers: Sequence[RerankProvider], expansion: str | None = None
) -> list[RunSpec]:
    """The shipped defaults end to end: no overrides at all (RRF, stemming off, ...).

    Post-hoc rows on test (the review's issue 3): they describe what users get and are never
    used to choose anything. ``expansion`` adds rows for the dev-selected expansion mode.
    """
    specs = [RunSpec(s.name, s.mode, s.overrides, s.reranker, "shipped")
             for s in main_specs({}, rerankers)]  # fmt: skip
    if expansion is not None:
        over = {"query_expansion": expansion}
        specs.append(RunSpec(f"hybrid_rrf+{expansion}", SearchMode.HYBRID, over, None, "shipped"))
        specs += [
            RunSpec(f"hybrid_rerank_{p.value}+{expansion}", SearchMode.HYBRID_RERANK, over, p,
                    "shipped")
            for p in rerankers
        ]  # fmt: skip
    return specs


@dataclass
class ExpansionDecision:
    deciding_run: str
    default_score: float
    candidates: dict[str, float]  # mode -> deciding-run dev NDCG@10
    guard: dict[str, dict[str, float]]  # mode -> {guard type: delta vs off}
    chosen: str
    reason: str


@dataclass
class ExpansionOutcome:
    runs: list[RunResult]
    decision: ExpansionDecision


def _guard_deltas(run: RunResult, off: RunResult) -> dict[str, float]:
    out = {}
    for query_type in EXPANSION_GUARD_TYPES:
        a, b = run.per_type().get(query_type), off.per_type().get(query_type)
        if a is not None and b is not None:
            out[query_type] = a[SELECTION_METRIC] - b[SELECTION_METRIC]
    return out


def evaluate_expansion_dev(
    source: ServiceSource,
    base: Settings,
    queries: Sequence[GoldenQuery],
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> ExpansionOutcome:
    """Query expansion off vs each mode, on dev, with the shipped defaults (D-025).

    Rule: pick the mode with the best hybrid_rrf dev NDCG@10 if it beats "off" by more than
    SELECTION_MIN_GAIN and no guard type (exact_sku, partial_model) drops by more than that.
    The local-rerank rows are reported, not used to decide.
    """
    deciding = RunSpec("hybrid_rrf", SearchMode.HYBRID)
    reranked = RunSpec("hybrid_rerank_local", SearchMode.HYBRID_RERANK,
                       reranker=RerankProvider.LOCAL)  # fmt: skip
    runs: dict[tuple[str, str], RunResult] = {}
    for spec in (deciding, reranked):
        for mode in ("off", *EXPANSION_MODES):
            runs[(spec.name, mode)] = run_spec(
                source, base,
                RunSpec(f"{spec.name} [query_expansion={mode!r}]", spec.mode,
                        {"query_expansion": mode}, spec.reranker, "query_expansion"),
                queries, progress=progress,
            )  # fmt: skip
    off = runs[(deciding.name, "off")]
    default_score = off.overall()[SELECTION_METRIC]
    candidates = {m: runs[(deciding.name, m)].overall()[SELECTION_METRIC] for m in EXPANSION_MODES}
    guard = {m: _guard_deltas(runs[(deciding.name, m)], off) for m in EXPANSION_MODES}
    allowed = [m for m in EXPANSION_MODES
               if all(d >= -SELECTION_MIN_GAIN for d in guard[m].values())]  # fmt: skip
    best = max(allowed, key=lambda m: candidates[m], default=None)
    if best is not None and candidates[best] - default_score > SELECTION_MIN_GAIN:
        chosen = best
        reason = f"dev {SELECTION_METRIC} +{candidates[best] - default_score:.4f} over off"
    else:
        chosen = "off"
        top = max(candidates.values()) - default_score
        reason = f"no mode beats off by > {SELECTION_MIN_GAIN} with the guard (best {top:+.4f})"
    decision = ExpansionDecision(deciding.name, default_score, candidates, guard, chosen, reason)
    return ExpansionOutcome(list(runs.values()), decision)
