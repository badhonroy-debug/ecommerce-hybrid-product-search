"""Evaluation runner, threshold tuning, selection rule, result files and report rendering."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import EvalConfigMismatchError, EvalConfigMissingError
from shopsearch.evaluation import report as rep
from shopsearch.evaluation import results as res
from shopsearch.evaluation.run_eval import (
    SELECTION_MIN_GAIN,
    QueryRecord,
    RunResult,
    RunSpec,
    evaluate_dev,
    evaluate_test,
    run_spec,
    run_to_json,
    tune_threshold,
    zero_scores,
)
from shopsearch.factory import build_search_service
from shopsearch.indexing import tokenization_config
from shopsearch.models import GoldenQuery, Product, QueryType, RerankProvider, SearchMode
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    dense_document_text,
    write_collection,
)
from shopsearch.retrieval.rerankers import NoopReranker
from shopsearch.service import SearchService
from tests.fakes import FakeEmbedder, FakeReranker

PRODUCTS = generate_catalog(200, 42)


class FakeSource:
    """ServiceSource over in-memory components (offline)."""

    has_cohere = False

    def __init__(self) -> None:
        self.client = QdrantClient(location=":memory:")
        self.embedder = FakeEmbedder(dim=384)
        vectors = self.embedder.embed_documents([dense_document_text(p) for p in PRODUCTS])
        write_collection(self.client, PRODUCTS, vectors, 384)
        self.reranker = FakeReranker()
        self.built: list[Settings] = []

    def service(self, settings: Settings) -> SearchService:
        self.built.append(settings)
        config = tokenization_config(settings)
        return build_search_service(
            settings, PRODUCTS, [document_tokens(p, config) for p in PRODUCTS],
            embedder=self.embedder, dense=QdrantDenseRetriever(self.client),
            rerankers={RerankProvider.LOCAL: self.reranker, RerankProvider.NONE: NoopReranker()},
            owns_components=False,
        )  # fmt: skip

    def cohere_api_calls(self) -> int:
        return 0


@pytest.fixture
def source() -> Iterator[FakeSource]:
    fake = FakeSource()
    yield fake
    fake.client.close()


def _queries() -> list[GoldenQuery]:
    speakers = {p.product_id: 2 for p in PRODUCTS if p.subcategory == "speakers"}
    mugs = {p.product_id: 2 for p in PRODUCTS if p.subcategory == "travel mugs"}
    target: Product = PRODUCTS[7]
    return [
        GoldenQuery(query_id="q1", query="portable speaker", query_type="semantic",
                    relevant=speakers, split="dev"),
        GoldenQuery(query_id="q2", query="travel mug", query_type="synonym",
                    relevant=mugs, split="dev"),
        GoldenQuery(query_id="q3", query=target.sku, query_type="exact_sku",
                    relevant={target.product_id: 2}, split="dev"),
        GoldenQuery(query_id="q4", query="lawn mower", query_type="zero_result", split="dev"),
    ]  # fmt: skip


# ------------------------------------------------------------------ runner
def test_run_spec_records(source: FakeSource, make_settings: Callable[..., Settings]) -> None:
    spec = RunSpec("hybrid_rerank_local", SearchMode.HYBRID_RERANK, {}, RerankProvider.LOCAL)
    run = run_spec(source, make_settings(), spec, _queries())
    by_id = {r.query_id: r for r in run.records}
    assert set(by_id) == {"q1", "q2", "q3", "q4"}
    assert by_id["q4"].metrics == {}  # zero-result: not in retrieval metrics
    assert by_id["q3"].top_rerank_score == math.inf  # exact SKU fast path
    assert by_id["q3"].metrics["hit@1"] == 1.0
    assert by_id["q3"].reranked is None  # fast path: no rerank attempted, so not a "fallback"
    assert by_id["q1"].reranked is True
    assert run.not_reranked() == 0
    assert len(by_id["q1"].ranked) <= 50
    assert len(run.answerable) == 3
    assert set(run.per_type()) == {"semantic", "synonym", "exact_sku"}
    assert run.per_type()["semantic"]["n"] == 1
    assert run.overall()["hit@1"] == pytest.approx(
        sum(r.metrics["hit@1"] for r in run.answerable) / 3
    )
    latency = run.latency()
    assert {"rerank", "total"} <= set(latency)
    assert latency["total"]["p95"] >= latency["total"]["p50"]


def test_run_spec_applies_overrides(
    source: FakeSource, make_settings: Callable[..., Settings]
) -> None:
    run_spec(
        source, make_settings(), RunSpec("x", SearchMode.BM25, {"bm25_stemming": True}), _queries()
    )
    assert source.built[-1].bm25_stemming is True


def test_run_to_json_shape(source: FakeSource, make_settings: Callable[..., Settings]) -> None:
    spec = RunSpec("r", SearchMode.HYBRID_RERANK, {}, RerankProvider.LOCAL)
    run = run_spec(source, make_settings(), spec, _queries())
    data = run_to_json(run, {"local": 0.5})
    json.dumps(data)  # serializable (no inf)
    assert data["not_reranked"] == 0
    assert data["zero_result"]["threshold"] == 0.5
    q3 = next(q for q in data["per_query"] if q["query_id"] == "q3")
    assert q3["top_rerank_score"] is None  # inf is stored as null


# ------------------------------------------------------------------ zero-result thresholds
def _rec(qid: str, kind: str, top: float | None) -> QueryRecord:
    metrics = {} if kind.startswith("zero") else {"ndcg@10": 1.0}
    return QueryRecord(qid, kind, [], metrics, top, True, {}, 1.0)


def test_tune_threshold_separates_and_prefers_lowest() -> None:
    records = [
        _rec("z1", "zero_result", 0.1),
        _rec("z2", "zero_result_hard", 0.2),
        _rec("z3", "zero_result", None),  # no hits at all counts as abstaining
        _rec("a1", "semantic", 0.8),
        _rec("a2", "attribute", 0.9),
        _rec("a3", "exact_sku", math.inf),
    ]
    tuned = tune_threshold(records)
    assert tuned.threshold == pytest.approx(0.5)  # midpoint of 0.2 and 0.8, the lowest perfect one
    assert tuned.balanced_accuracy == 1.0
    assert tuned.zero_result_accuracy == 1.0
    assert tuned.zero_result_hard_accuracy == 1.0
    assert tuned.false_abstain_rate == 0.0


def test_zero_scores_counts_errors_both_ways() -> None:
    records = [_rec("z1", "zero_result", 0.9), _rec("a1", "semantic", 0.1)]
    scored = zero_scores(records, 0.5)
    assert scored.zero_result_accuracy == 0.0
    assert scored.zero_result_hard_accuracy is None
    assert scored.false_abstain_rate == 1.0
    assert scored.balanced_accuracy == 0.0


# ------------------------------------------------------------------ dev selection / test run
def test_evaluate_dev_selection_rule(
    source: FakeSource, make_settings: Callable[..., Settings]
) -> None:
    outcome = evaluate_dev(source, make_settings(), _queries(), [RerankProvider.LOCAL])
    assert set(outcome.main) == {
        "bm25",
        "dense",
        "hybrid_rrf",
        "hybrid_convex",
        "hybrid_rerank_local",
    }
    knobs = {d.knob for d in outcome.decisions}
    assert knobs == {"fusion_method", "bm25_stemming", "bm25_boosts", "rrf_k",
                     "embed_query_prefix", "rerank_candidates"}  # fmt: skip
    for d in outcome.decisions:
        best = max(d.candidates.values())
        changed = d.chosen != d.default
        assert changed == (best - d.default_score > SELECTION_MIN_GAIN), d
    assert all(r.spec.group != "main" for r in outcome.ablations)
    assert set(outcome.thresholds) == {"local"}
    assert set(outcome.final_runs) == {"hybrid_rerank_local"}


def test_evaluate_test_uses_given_overrides_only(
    source: FakeSource, make_settings: Callable[..., Settings]
) -> None:
    runs = evaluate_test(source, make_settings(), _queries(), [RerankProvider.LOCAL],
                         {"rrf_k": 20})  # fmt: skip
    assert [r.spec.name for r in runs] == [
        "bm25", "dense", "hybrid_rrf", "hybrid_convex", "hybrid_rerank_local",
    ]  # fmt: skip
    assert all(s.rrf_k == 20 for s in source.built)


# ------------------------------------------------------------------ result files
def test_final_config_guards(tmp_path: Path) -> None:
    with pytest.raises(EvalConfigMissingError, match="eval --split dev --compare"):
        res.read_final_config(tmp_path, "c", "g")
    (tmp_path / res.FINAL_FILE).write_text(
        json.dumps({"catalog_sha256": "c", "golden_sha256": "OLD", "overrides": {}}),
        encoding="utf-8",
    )
    with pytest.raises(EvalConfigMismatchError, match="golden_sha256"):
        res.read_final_config(tmp_path, "c", "g")
    assert res.read_final_config(tmp_path, "c", "OLD")["overrides"] == {}


def test_write_dev_and_test_files_and_report(
    source: FakeSource, make_settings: Callable[..., Settings], tmp_path: Path
) -> None:
    settings = make_settings()
    outcome = evaluate_dev(source, settings, _queries(), [RerankProvider.LOCAL])
    meta = res.metadata(settings, "cat", "gold")
    written = res.write_dev(tmp_path, outcome, meta)
    assert [p.name for p in written] == [res.DEV_FILE, res.FINAL_FILE]
    final = res.read_final_config(tmp_path, "cat", "gold")
    runs = evaluate_test(source, settings, _queries(), [RerankProvider.LOCAL], final["overrides"])
    res.write_test(tmp_path, runs, final, meta)

    report_path = tmp_path / "EVALUATION.md"
    original = (
        "# Evaluation\n\nHand-written intro.\n\n"
        + f"{rep.BEGIN}\nold\n{rep.END}\n\nHand-written analysis.\n"
    )
    report_path.write_text(original, encoding="utf-8")
    rendered = rep.render(res.read_results(tmp_path, res.DEV_FILE),
                          res.read_results(tmp_path, res.TEST_FILE))  # fmt: skip
    rep.update_report(report_path, rendered)
    text = report_path.read_text(encoding="utf-8")
    assert text.startswith("# Evaluation\n\nHand-written intro.")
    assert text.rstrip().endswith("Hand-written analysis.")
    assert "\nold\n" not in text
    for heading in ("NDCG@10 per query type (main result)", "zero-result queries",
                    "latency per stage", "knob decisions"):  # fmt: skip
        assert heading in text
    assert "**" in text  # best values are bolded
    assert "| semantic (n=1) |" in text


def test_update_report_creates_markers_when_missing(tmp_path: Path) -> None:
    path = tmp_path / "EVALUATION.md"
    path.write_text("# Evaluation\n\nNo markers yet.\n", encoding="utf-8")
    rep.update_report(path, f"{rep.BEGIN}\nTABLE\n{rep.END}")
    text = path.read_text(encoding="utf-8")
    assert "No markers yet." in text
    assert "TABLE" in text
    rep.update_report(path, f"{rep.BEGIN}\nTABLE2\n{rep.END}")
    assert "TABLE2" in path.read_text(encoding="utf-8")
    assert "TABLE\n" not in path.read_text(encoding="utf-8")


def test_run_result_not_reranked_count() -> None:
    records = [_rec("a", "semantic", 0.5), QueryRecord("b", "semantic", [], {"ndcg@10": 0.0},
                                                        None, False, {}, 1.0)]  # fmt: skip
    run = RunResult(
        RunSpec("r", SearchMode.HYBRID_RERANK, {}, RerankProvider.LOCAL), records, 0, 1.0
    )
    assert run.not_reranked() == 1


def test_query_types_cover_report_order() -> None:
    assert QueryType.SEMANTIC.value in rep.TYPE_ORDER
    assert QueryType.ZERO_RESULT.value not in rep.TYPE_ORDER
