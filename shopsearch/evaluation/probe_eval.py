"""Run the probe set (data/probe_queries.yaml, D-028) with the shipped configuration.

Reported per run:
* zero_result: share of probes flagged as weak (best rerank score below the dev threshold),
  split into clear and hard ones; and the false-weak rate on the answerable probes.
* negation: NDCG@10 (labels describe what fits instead of the negated thing).
* price: NDCG@10 and constraint satisfaction@5 (share of the top 5 that meet the price/stock
  constraint), with query-text filter parsing on (shipped) and off.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from shopsearch.config import Settings
from shopsearch.data.probes import ProbeQuery, probe_labels
from shopsearch.evaluation.metrics import mean
from shopsearch.evaluation.run_eval import (
    QueryRecord,
    RunResult,
    RunSpec,
    ServiceSource,
    run_spec,
)
from shopsearch.models import GoldenQuery, Product, QueryType, RerankProvider, SearchMode

_TYPE = {"negation": QueryType.SEMANTIC, "price": QueryType.FILTERED}


def as_golden(probe: ProbeQuery, products: Sequence[Product]) -> GoldenQuery:
    if probe.kind == "zero_result":
        qtype = QueryType.ZERO_RESULT_HARD if probe.hard else QueryType.ZERO_RESULT
        return GoldenQuery(query_id=probe.id, query=probe.query, query_type=qtype, split="test")
    return GoldenQuery(query_id=probe.id, query=probe.query, query_type=_TYPE[probe.kind],
                       relevant=probe_labels(products, probe), split="test")  # fmt: skip


def probe_specs(rerankers: Sequence[RerankProvider], expansion: str | None) -> list[RunSpec]:
    specs = [
        RunSpec(f"hybrid_rerank_{p.value}", SearchMode.HYBRID_RERANK, {}, p, "probes")
        for p in rerankers
    ]
    specs.append(RunSpec("hybrid_rrf", SearchMode.HYBRID, {}, None, "probes"))
    if RerankProvider.LOCAL in rerankers:
        specs.append(
            RunSpec("hybrid_rerank_local [parse_query_filters=False]", SearchMode.HYBRID_RERANK,
                    {"parse_query_filters": False}, RerankProvider.LOCAL, "probes")
        )  # fmt: skip
        if expansion is not None:
            specs.append(
                RunSpec(f"hybrid_rerank_local+{expansion}", SearchMode.HYBRID_RERANK,
                        {"query_expansion": expansion}, RerankProvider.LOCAL, "probes")
            )  # fmt: skip
    return specs


def summarize(
    run: RunResult, probes: Sequence[ProbeQuery], products: Sequence[Product]
) -> dict[str, Any]:
    by_probe = {p.id: p for p in probes}
    by_product = {p.product_id: p for p in products}
    records = {r.query_id: r for r in run.records}

    def rate(ids: list[str]) -> float | None:
        return mean([1.0 if records[i].weak_match else 0.0 for i in ids]) if ids else None

    def ndcg(kind: str) -> float | None:
        ids = [p.id for p in probes if p.kind == kind]
        return mean([records[i].metrics["ndcg@10"] for i in ids]) if ids else None

    zero = [p for p in probes if p.kind == "zero_result"]
    answerable = [p.id for p in probes if p.kind != "zero_result"]
    satisfaction = []
    for probe in (p for p in probes if p.kind == "price"):
        top = records[probe.id].ranked[:5]
        constraint = by_probe[probe.id].constraint
        if top and constraint is not None:
            ok = [constraint.satisfied_by(by_product[pid]) for pid in top]
            satisfaction.append(sum(ok) / len(ok))
        else:
            satisfaction.append(0.0)
    reranked = run.spec.mode is SearchMode.HYBRID_RERANK
    return {
        "name": run.spec.name,
        "overrides": run.spec.overrides,
        "reranker": run.spec.reranker.value if run.spec.reranker else None,
        "expansion_api_calls": run.expansion_calls,
        "cohere_api_calls": run.api_calls,
        "zero_weak_rate": rate([p.id for p in zero]) if reranked else None,
        "zero_clear_weak_rate": rate([p.id for p in zero if not p.hard]) if reranked else None,
        "zero_hard_weak_rate": rate([p.id for p in zero if p.hard]) if reranked else None,
        "answerable_weak_rate": rate(answerable) if reranked else None,
        "negation_ndcg@10": ndcg("negation"),
        "price_ndcg@10": ndcg("price"),
        "price_satisfaction@5": mean(satisfaction) if satisfaction else None,
        "counts": {
            "zero_result": len(zero),
            "zero_result_hard": sum(1 for p in zero if p.hard),
            "negation": sum(1 for p in probes if p.kind == "negation"),
            "price": sum(1 for p in probes if p.kind == "price"),
        },
        "per_query": [_probe_json(r) for r in run.records],
    }


def _probe_json(record: QueryRecord) -> dict[str, Any]:
    top = record.top_rerank_score
    return {
        "id": record.query_id,
        "weak_match": record.weak_match,
        "top3": record.ranked[:3],
        "top_rerank_score": None if top is None or math.isinf(top) else round(top, 4),
        "expansions": record.expansions,
        **({"ndcg@10": round(record.metrics["ndcg@10"], 4)} if record.metrics else {}),
    }


def evaluate_probes(
    source: ServiceSource,
    base: Settings,
    probes: Sequence[ProbeQuery],
    products: Sequence[Product],
    rerankers: Sequence[RerankProvider],
    *,
    expansion: str | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> list[dict[str, Any]]:
    queries = [as_golden(p, products) for p in probes]
    flagged = base.model_copy(update={"abstain_mode": "flag"})  # measure weak_match
    return [
        summarize(run_spec(source, flagged, spec, queries, progress=progress), probes, products)
        for spec in probe_specs(rerankers, expansion)
    ]
