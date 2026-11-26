"""Evaluation result files (docs/eval/*.json) and the frozen final configuration.

final_config.json is written only by the dev split (--compare). The test split refuses to
run without it, or if the catalog / golden files changed since it was written (D-008).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from shopsearch.config import Settings
from shopsearch.errors import EvalConfigMismatchError, EvalConfigMissingError
from shopsearch.evaluation.run_eval import (
    SELECTION_METRIC,
    SELECTION_MIN_GAIN,
    DevOutcome,
    ExpansionOutcome,
    RunResult,
    run_to_json,
)

DEV_FILE = "dev_results.json"
TEST_FILE = "test_results.json"
FINAL_FILE = "final_config.json"
SHIPPED_FILE = "test_shipped_default.json"  # post-hoc, never used for selection (D-029)
EXPANSION_FILE = "dev_expansion.json"  # dev-only query expansion study (D-025)
PROBES_FILE = "probe_results.json"  # probe set results (D-028)
PACKAGES = ("rank-bm25", "fastembed", "qdrant-client", "cohere", "onnxruntime", "anthropic")


def _versions() -> dict[str, str]:
    out = {}
    for package in PACKAGES:
        try:
            out[package] = version(package)
        except PackageNotFoundError:  # pragma: no cover
            out[package] = "not installed"
    return out


def metadata(settings: Settings, catalog_sha: str, golden_sha: str) -> dict[str, Any]:
    return {
        "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "catalog_sha256": catalog_sha,
        "golden_sha256": golden_sha,
        "versions": _versions(),
        "settings": {
            "embedding_model": settings.embedding_model,
            "local_rerank_model": settings.local_rerank_model,
            "cohere_rerank_model": settings.cohere_rerank_model,
            "candidates_per_retriever": settings.candidates_per_retriever,
            "rrf_k": settings.rrf_k,
            "rerank_candidates": settings.rerank_candidates,
            "bm25_k1": settings.bm25_k1,
            "bm25_b": settings.bm25_b,
            "bm25_title_boost": settings.bm25_title_boost,
            "bm25_brand_boost": settings.bm25_brand_boost,
            "bm25_stemming": settings.bm25_stemming,
            "embed_query_prefix": settings.embed_query_prefix,
            "rerank_max_doc_tokens": settings.rerank_max_doc_tokens,
            "fusion_method": settings.fusion_method,
            "abstain_mode": settings.abstain_mode,
            "parse_query_filters": settings.parse_query_filters,
            "query_expansion": settings.query_expansion,
            "query_expansion_model": settings.query_expansion_model,
            "query_expansion_n": settings.query_expansion_n,
        },
    }


def _write(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    return path


def write_dev(out_dir: Path, outcome: DevOutcome, meta: dict[str, Any]) -> list[Path]:
    thresholds = {name: z.threshold for name, z in outcome.thresholds.items()}
    final = {
        **meta,
        "overrides": outcome.final_overrides,
        "thresholds": thresholds,
        "threshold_tuning": {name: asdict(z) for name, z in outcome.thresholds.items()},
        "selection_rule": (
            f"one knob at a time against the defaults; a knob changes only if its deciding run's "
            f"dev {SELECTION_METRIC} improves by more than {SELECTION_MIN_GAIN}"
        ),
    }
    dev = {
        **meta,
        "split": "dev",
        "runs": [run_to_json(r) for r in outcome.main.values()],
        "ablations": [run_to_json(r) for r in outcome.ablations],
        "final_runs": [run_to_json(r, thresholds) for r in outcome.final_runs.values()],
        "decisions": [asdict(d) for d in outcome.decisions],
        "final_config": final,
    }
    return [_write(out_dir / DEV_FILE, dev), _write(out_dir / FINAL_FILE, final)]


def read_final_config(out_dir: Path, catalog_sha: str, golden_sha: str) -> dict[str, Any]:
    path = out_dir / FINAL_FILE
    if not path.is_file():
        raise EvalConfigMissingError(
            f"No final configuration at {path}.",
            hint="run `uv run shopsearch eval --split dev --compare` first (tuning is dev-only)",
        )
    final: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    for key, current in (("catalog_sha256", catalog_sha), ("golden_sha256", golden_sha)):
        if final.get(key) != current:
            raise EvalConfigMismatchError(
                f"{FINAL_FILE} was tuned on different data ({key} changed).",
                hint="re-run `uv run shopsearch eval --split dev --compare`",
            )
    return final


def write_test(
    out_dir: Path, runs: list[RunResult], final: dict[str, Any], meta: dict[str, Any]
) -> Path:
    thresholds = final.get("thresholds", {})
    data = {
        **meta,
        "split": "test",
        "final_config": {"overrides": final["overrides"], "thresholds": thresholds},
        "runs": [run_to_json(r, thresholds) for r in runs],
    }
    return _write(out_dir / TEST_FILE, data)


def read_results(out_dir: Path, name: str) -> dict[str, Any] | None:
    path = out_dir / name
    if not path.is_file():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def write_shipped(
    out_dir: Path,
    runs: list[RunResult],
    thresholds: dict[str, float],
    meta: dict[str, Any],
    expansion: str | None,
) -> Path:
    data = {
        **meta,
        "split": "test",
        "posthoc": True,
        "note": (
            "Shipped defaults end to end (no overrides). Run after the frozen test run to "
            "describe what users get; never used to choose any setting (D-029)."
        ),
        "expansion_rows": expansion,
        "thresholds": thresholds,
        "runs": [run_to_json(r, thresholds) for r in runs],
    }
    return _write(out_dir / SHIPPED_FILE, data)


def write_expansion(out_dir: Path, outcome: ExpansionOutcome, meta: dict[str, Any]) -> Path:
    data = {
        **meta,
        "split": "dev",
        "decision": asdict(outcome.decision),
        "runs": [run_to_json(r) for r in outcome.runs],
    }
    return _write(out_dir / EXPANSION_FILE, data)


def write_probes(out_dir: Path, runs: list[dict[str, Any]], meta: dict[str, Any]) -> Path:
    data = {**meta, "probe_set": "data/probe_queries.yaml", "runs": runs}
    return _write(out_dir / PROBES_FILE, data)


def chosen_expansion(out_dir: Path) -> str | None:
    """The dev-selected expansion mode, or None (no study yet, or "off" won)."""
    study = read_results(out_dir, EXPANSION_FILE)
    if study is None:
        return None
    chosen = study.get("decision", {}).get("chosen")
    return None if chosen in (None, "off") else str(chosen)
