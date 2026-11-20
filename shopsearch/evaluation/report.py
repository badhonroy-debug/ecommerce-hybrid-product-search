"""Render docs/EVALUATION.md tables from the result JSON files.

Only the text between the BEGIN/END markers is generated; the analysis around it is written by
hand and preserved on every re-render.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


def _overall(runs: list[dict[str, Any]]) -> list[str]:
    metrics = ["hit@1", "hit@5", "mrr@10", "ndcg@10", "recall@50"]
    columns = [[r["overall"][m] for r in runs] for m in metrics]
    bolded = [_bold_best(col) for col in columns]
    rows = [[r["name"], *[bolded[j][i] for j in range(len(metrics))]] for i, r in enumerate(runs)]
    return _table(["run", *metrics], rows)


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


def render(dev: dict[str, Any] | None, test: dict[str, Any] | None) -> str:
    out: list[str] = [BEGIN, ""]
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
            "",
            "### Test split: overall (answerable queries)",
            "",
            *_overall(test["runs"]),
            "",
            "### Test split: NDCG@10 per query type (main result)",
            "",
            *_per_type(test["runs"], "ndcg@10"),
            "",
            "### Test split: Hit@1 per query type",
            "",
            *_per_type(test["runs"], "hit@1"),
            "",
            "### Test split: Recall@50 per query type (candidate generation)",
            "",
            *_per_type(test["runs"], "recall@50"),
            "",
            "### Test split: zero-result queries (rerank modes only, D-007)",
            "",
            *_zero(test["runs"], final["thresholds"]),
            "",
            "### Test split: latency per stage (p50 / p95 ms)",
            "",
            *_latency(test["runs"]),
            "",
        ]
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
