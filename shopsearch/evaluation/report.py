"""Render docs/EVALUATION.md tables from the result JSON files.

Only the text between the BEGIN/END markers is generated; the analysis around it is written by
hand and preserved on every re-render.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from shopsearch.evaluation.metrics import bootstrap_ci, mean
from shopsearch.models import QueryType

BEGIN = "<!-- BEGIN GENERATED (shopsearch eval --report) -->"
END = "<!-- END GENERATED -->"
TYPE_ORDER = [
    t.value for t in QueryType if t not in (QueryType.ZERO_RESULT, QueryType.ZERO_RESULT_HARD)
]


def _f(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _best(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return max(present) if present else None


def _bold_best(values: list[float | None]) -> list[str]:
    best = _best(values)
    return [
        f"**{_f(v)}**" if v is not None and best is not None and abs(v - best) < 1e-12 else _f(v)
        for v in values
    ]


def _ndcg_by_query(run: dict[str, Any]) -> dict[str, float]:
    return {q["query_id"]: q["ndcg@10"] for q in run["per_query"] if "ndcg@10" in q}


def _ci(run: dict[str, Any]) -> str:
    low, high = bootstrap_ci(list(_ndcg_by_query(run).values()))
    return f"{low:.3f} to {high:.3f}"


def config_label(run: dict[str, Any], settings: dict[str, Any]) -> str:
    """Which fusion / stemming / expansion produced a row (the review's issue 3)."""
    over = run.get("overrides") or {}
    mode = run.get("mode", "")
    parts = []
    if mode in ("hybrid", "hybrid_rerank"):
        parts.append(str(over.get("fusion_method", settings.get("fusion_method", "rrf"))))
    if mode and mode != "dense":
        stemming = over.get("bm25_stemming", settings.get("bm25_stemming", False))
        parts.append("stemming " + ("on" if stemming else "off"))
    expansion = over.get("query_expansion", settings.get("query_expansion", "off"))
    if expansion != "off" and mode in ("hybrid", "hybrid_rerank"):
        parts.append(f"expansion {expansion}")
    return ", ".join(parts) or "-"


def _overall(runs: list[dict[str, Any]], settings: dict[str, Any] | None = None) -> list[str]:
    metrics = ["hit@1", "hit@5", "mrr@10", "ndcg@10", "recall@50"]
    columns = [[r["overall"][m] for r in runs] for m in metrics]
    bolded = [_bold_best(col) for col in columns]
    rows = []
    for i, r in enumerate(runs):
        label = [config_label(r, settings)] if settings is not None else []
        rows.append([r["name"], *label, *[bolded[j][i] for j in range(len(metrics))], _ci(r)])
    head = ["run", *(["config"] if settings is not None else []), *metrics, "ndcg@10 95% CI"]
    return _table(head, rows)


def _differences(runs: list[dict[str, Any]], pairs: list[tuple[str, str]]) -> list[str]:
    """Paired bootstrap over queries: is run A's NDCG@10 really above run B's?"""
    by_name = {r["name"]: _ndcg_by_query(r) for r in runs}
    rows = []
    for a, b in pairs:
        if a not in by_name or b not in by_name:
            continue
        shared = [q for q in by_name[a] if q in by_name[b]]
        diffs = [by_name[a][q] - by_name[b][q] for q in shared]
        low, high = bootstrap_ci(diffs)
        verdict = "yes" if low > 0 or high < 0 else "no (within noise)"
        ci = f"{low:+.3f} to {high:+.3f}"
        rows.append([f"{a} minus {b}", f"{mean(diffs):+.3f}", ci, verdict])
    head = ["difference (ndcg@10)", "mean", "95% CI (paired bootstrap)", "significant?"]
    return _table(head, rows)


def _per_type(runs: list[dict[str, Any]], metric: str) -> list[str]:
    rows = []
    for query_type in TYPE_ORDER:
        values: list[float | None] = [r["per_type"].get(query_type, {}).get(metric) for r in runs]
        if all(v is None for v in values):
            continue
        n = next(int(r["per_type"][query_type]["n"]) for r in runs if query_type in r["per_type"])
        rows.append([f"{query_type} (n={n})", *_bold_best(values)])
    rows.append(["**all answerable**", *_bold_best([r["overall"][metric] for r in runs])])
    return _table(["query type", *[r["name"] for r in runs]], rows)


def _latency(runs: list[dict[str, Any]]) -> list[str]:
    stages = ["embed", "dense", "bm25", "fusion", "rerank", "total"]
    rows = []
    for r in runs:
        lat = r["latency_ms"]
        cells = [f"{lat[s]['p50']:.1f} / {lat[s]['p95']:.1f}" if s in lat else "-" for s in stages]
        rows.append([r["name"], *cells])
    return _table(["run (p50 / p95 ms)", *stages], rows)


def _zero(runs: list[dict[str, Any]], thresholds: dict[str, float]) -> list[str]:
    rows = []
    for r in runs:
        z = r.get("zero_result")
        if z is None:
            rows.append([r["name"], "n/a", "n/a", "n/a", "n/a"])
            continue
        rows.append([
            r["name"], _f(thresholds.get(r["reranker"]), 4), _f(z["zero_result_accuracy"]),
            _f(z["zero_result_hard_accuracy"]), _f(z["false_abstain_rate"]),
        ])  # fmt: skip
    return _table(
        ["run", "threshold (dev)", "zero_result acc", "zero_result_hard acc", "false-abstain rate"],
        rows,
    )


def _decisions(dev: dict[str, Any]) -> list[str]:
    rows = []
    for d in dev["decisions"]:
        candidates = ", ".join(f"{k}: {v:.4f}" for k, v in d["candidates"].items())
        rows.append([
            f"`{d['knob']}`", f"{d['default']!r}", f"{d['default_score']:.4f}", candidates,
            f"**{d['chosen']!r}**", d["reason"],
        ])  # fmt: skip
    return _table(
        ["knob", "default", "default dev ndcg@10", "alternatives (dev ndcg@10)", "chosen", "why"],
        rows,
    )


def _ablation_detail(dev: dict[str, Any]) -> list[str]:
    runs = [*dev["runs"], *dev["ablations"]]
    rows = [[r["name"], _f(r["overall"]["ndcg@10"]), _f(r["overall"]["hit@1"]),
             _f(r["overall"]["recall@50"])] for r in runs]  # fmt: skip
    return _table(["dev run", "ndcg@10", "hit@1", "recall@50"], rows)


FINAL_PAIRS = [
    ("hybrid_rrf", "hybrid_convex"),
    ("hybrid_rrf", "dense"),
    ("hybrid_rrf", "bm25"),
    ("hybrid_rerank_local", "hybrid_convex"),
    ("hybrid_rerank_cohere", "hybrid_convex"),
    ("hybrid_rerank_cohere", "hybrid_rerank_local"),
]
SHIPPED_PAIRS = [
    ("hybrid_rrf", "dense"),
    ("hybrid_rrf", "bm25"),
    ("hybrid_rrf", "hybrid_convex"),
    ("hybrid_rerank_local", "hybrid_rrf"),
    ("hybrid_rerank_cohere", "hybrid_rrf"),
    ("hybrid_rerank_cohere", "hybrid_rerank_local"),
]


def _shipped_pairs(runs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    pairs = list(SHIPPED_PAIRS)
    for r in runs:  # expansion rows vs the same run without expansion
        if "+" in r["name"]:
            pairs.append((r["name"], r["name"].split("+", 1)[0]))
    return pairs


def _test_tables(
    test: dict[str, Any], thresholds: dict[str, float], pairs: list[tuple[str, str]], title: str
) -> list[str]:
    settings = test.get("settings", {})
    return [
        f"### {title}: overall (answerable queries)",
        "",
        *_overall(test["runs"], settings),
        "",
        f"### {title}: is the difference real? (NDCG@10, paired bootstrap over queries)",
        "",
        *_differences(test["runs"], pairs),
        "",
        f"### {title}: NDCG@10 per query type (main result)",
        "",
        *_per_type(test["runs"], "ndcg@10"),
        "",
        f"### {title}: Recall@50 per query type (candidate generation)",
        "",
        *_per_type(test["runs"], "recall@50"),
        "",
        f"### {title}: zero-result queries (rerank modes only, D-007)",
        "",
        *_zero(test["runs"], thresholds),
        "",
    ]


def _expansion_row(run: dict[str, Any]) -> list[str]:
    per_type = run["per_type"]

    def cell(query_type: str, metric: str) -> str:
        return _f(per_type.get(query_type, {}).get(metric))

    return [
        run["name"],
        _f(run["overall"]["ndcg@10"]),
        _f(run["overall"]["recall@50"]),
        cell("semantic", "ndcg@10"),
        cell("synonym", "ndcg@10"),
        cell("semantic", "recall@50"),
        cell("synonym", "recall@50"),
        cell("exact_sku", "ndcg@10"),
        cell("partial_model", "ndcg@10"),
        str(run.get("expansion_api_calls", 0)),
    ]


def _expansion(study: dict[str, Any]) -> list[str]:
    d = study["decision"]
    guard = "; ".join(
        f"{mode}: " + ", ".join(f"{t} {v:+.3f}" for t, v in deltas.items())
        for mode, deltas in d["guard"].items()
    )
    head = [
        "dev run", "ndcg@10", "recall@50", "semantic ndcg", "synonym ndcg", "semantic R@50",
        "synonym R@50", "exact_sku ndcg", "partial_model ndcg", "API calls",
    ]  # fmt: skip
    return [
        "### Dev split: LLM query expansion study (D-025)",
        "",
        f"Model `{study['settings'].get('query_expansion_model')}`, "
        f"{study['settings'].get('query_expansion_n')} paraphrases. Decided on "
        f"`{d['deciding_run']}`: **chose `{d['chosen']}`** ({d['reason']}). "
        f"Guard (NDCG@10 change vs off): {guard}.",
        "Reproduce: `uv run shopsearch eval --split dev --expansion` (cached answers are free).",
        "",
        *_table(head, [_expansion_row(r) for r in study["runs"]]),
        "",
    ]


def _probes(probes: dict[str, Any]) -> list[str]:
    counts = probes["runs"][0]["counts"] if probes["runs"] else {}
    rows = [
        [
            r["name"],
            _f(r["zero_weak_rate"]),
            _f(r["zero_clear_weak_rate"]),
            _f(r["zero_hard_weak_rate"]),
            _f(r["answerable_weak_rate"]),
            _f(r["negation_ndcg@10"]),
            _f(r["price_ndcg@10"]),
            _f(r["price_satisfaction@5"]),
        ]
        for r in probes["runs"]
    ]
    head = [
        "run", "zero weak", "zero clear weak", "zero hard weak", "answerable weak",
        "negation ndcg@10", "price ndcg@10", "price ok@5",
    ]  # fmt: skip
    return [
        "### Probe set (data/probe_queries.yaml, D-028; held out, never tuned on)",
        "",
        f"{counts.get('zero_result', 0)} zero-result probes "
        f"({counts.get('zero_result_hard', 0)} hard), {counts.get('negation', 0)} negation, "
        f"{counts.get('price', 0)} price-in-text. *Weak* = best rerank score below the dev "
        "threshold; *price ok@5* = share of the top 5 meeting the price/stock constraint. "
        "Reproduce: `uv run shopsearch eval --probes`.",
        "",
        *_table(head, rows),
        "",
    ]


def render(
    dev: dict[str, Any] | None,
    test: dict[str, Any] | None,
    shipped: dict[str, Any] | None = None,
    expansion: dict[str, Any] | None = None,
    probes: dict[str, Any] | None = None,
) -> str:
    out: list[str] = [BEGIN, ""]
    if shipped is not None:
        out += [
            "### Shipped defaults on the test split (post-hoc, D-029)",
            "",
            "What users get with no overrides (the `.env.example` defaults). Run *after* the "
            "frozen final-config test run below, only to describe the shipped system; nothing "
            "was chosen from it. Reproduce: `uv run shopsearch eval --split test --config "
            "shipped`.",
            f"Created {shipped['created']}; settings `{shipped['settings']}`.",
            "",
            *_test_tables(
                shipped,
                shipped.get("thresholds", {}),
                _shipped_pairs(shipped["runs"]),
                "Shipped defaults",
            ),
        ]
    if test is not None:
        final = test["final_config"]
        cohere_calls = sum(r["cohere_api_calls"] for r in test["runs"])
        fallbacks = {r["name"]: r["not_reranked"] for r in test["runs"] if r["not_reranked"]}
        out += [
            "### Configuration used for the test split",
            "",
            f"- Final overrides chosen on dev: `{final['overrides'] or 'none (all defaults)'}`",
            f"- Zero-result thresholds (tuned on dev): `{final['thresholds']}`",
            f"- Catalog sha256 `{test['catalog_sha256'][:12]}…`, golden sha256 "
            f"`{test['golden_sha256'][:12]}…`, created {test['created']}",
            f"- Versions: `{test['versions']}`",
            f"- Settings: `{test['settings']}`",
            f"- Cohere API calls during this run: {cohere_calls} (others came from the disk cache)",
            f"- Queries not reranked (fallback to fused order): {fallbacks or 'none'}",
            "- Reproduce: `uv run shopsearch eval --split test` (reads final_config.json).",
            "",
            *_test_tables(test, final["thresholds"], FINAL_PAIRS, "Test split (final config)"),
            "### Test split (final config): Hit@1 per query type",
            "",
            *_per_type(test["runs"], "hit@1"),
            "",
            "### Test split (final config): latency per stage (p50 / p95 ms)",
            "",
            *_latency(test["runs"]),
            "",
        ]
    if probes is not None:
        out += _probes(probes)
    if expansion is not None:
        out += _expansion(expansion)
    if dev is not None:
        out += [
            "### Dev split: knob decisions (one at a time)",
            "",
            f"Rule: {dev['final_config']['selection_rule']}.",
            "",
            *_decisions(dev),
            "",
            "### Dev split: every run",
            "",
            *_ablation_detail(dev),
            "",
            "### Dev split: NDCG@10 per query type (default configuration)",
            "",
            *_per_type(dev["runs"], "ndcg@10"),
            "",
        ]
    out.append(END)
    return "\n".join(out)


def update_report(path: Path, generated: str) -> None:
    """Replace the generated block, keeping hand-written text around it."""
    text = (
        path.read_text(encoding="utf-8") if path.is_file() else f"# Evaluation\n\n{BEGIN}\n{END}\n"
    )
    if BEGIN not in text or END not in text:
        text = text.rstrip() + f"\n\n{BEGIN}\n{END}\n"
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    path.write_text(head + generated + tail, encoding="utf-8", newline="\n")
