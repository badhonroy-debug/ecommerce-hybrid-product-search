"""Evaluation additions after the week-3 review: shipped rows, expansion study, probes, CIs."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient

from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.data.probes import ProbeQuery, check_probes, parse_probes
from shopsearch.evaluation.metrics import bootstrap_ci
from shopsearch.evaluation.probe_eval import evaluate_probes, probe_specs
from shopsearch.evaluation.report import config_label, render
from shopsearch.evaluation.run_eval import (
    EXPANSION_MODES,
    evaluate_expansion_dev,
    run_to_json,
    shipped_specs,
)
from shopsearch.factory import build_search_service
from shopsearch.indexing import tokenization_config
from shopsearch.models import GoldenQuery, QueryType, RerankProvider, SearchMode
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    dense_document_text,
    write_collection,
)
from shopsearch.retrieval.rerankers import NoopReranker
from shopsearch.service import SearchService
from tests.fakes import FakeEmbedder, FakeExpander, FakeReranker

PRODUCTS = generate_catalog(200, 42)


class ExpandingSource:
    """ServiceSource with a fake expander (offline)."""

    has_cohere = False

    def __init__(self) -> None:
        self.client = QdrantClient(location=":memory:")
        self.embedder = FakeEmbedder(dim=384)
        vectors = self.embedder.embed_documents([dense_document_text(p) for p in PRODUCTS])
        write_collection(self.client, PRODUCTS, vectors, 384)
        self.expander = FakeExpander()

    def service(self, settings: Settings) -> SearchService:
        config = tokenization_config(settings)
        return build_search_service(
            settings, PRODUCTS, [document_tokens(p, config) for p in PRODUCTS],
            embedder=self.embedder, dense=QdrantDenseRetriever(self.client),
            rerankers={RerankProvider.LOCAL: FakeReranker(), RerankProvider.NONE: NoopReranker()},
            expander=self.expander, owns_components=False,
        )  # fmt: skip

    def cohere_api_calls(self) -> int:
        return 0

    def expansion_api_calls(self) -> int:
        return self.expander.api_calls


@pytest.fixture
def source() -> Iterator[ExpandingSource]:
    fake = ExpandingSource()
    yield fake
    fake.client.close()


def _queries() -> list[GoldenQuery]:
    p0, p1 = PRODUCTS[0], PRODUCTS[1]
    return [
        GoldenQuery(query_id="s1", query=p0.sku, query_type=QueryType.EXACT_SKU,
                    relevant={p0.product_id: 2}, split="dev"),
        GoldenQuery(query_id="m1", query=f"{p1.subcategory} {p1.attributes['model']}",
                    query_type=QueryType.PARTIAL_MODEL, relevant={p1.product_id: 2}, split="dev"),
        GoldenQuery(query_id="q1", query=p0.subcategory, query_type=QueryType.SEMANTIC,
                    relevant={p0.product_id: 2}, split="dev"),
        GoldenQuery(query_id="z1", query="lawn mower", query_type=QueryType.ZERO_RESULT,
                    split="dev"),
    ]  # fmt: skip


# ------------------------------------------------------------------ shipped rows (D-029)
def test_shipped_specs_have_no_overrides_except_labelled_rows() -> None:
    specs = shipped_specs([RerankProvider.LOCAL])
    by_name = {s.name: s for s in specs}
    # rrf is the shipped default; naming it keeps the row RRF even if .env changes FUSION_METHOD
    assert by_name["hybrid_rrf"].overrides == {"fusion_method": "rrf"}
    assert by_name["hybrid_rerank_local"].overrides == {}
    assert by_name["bm25"].overrides == {}
    assert by_name["dense"].overrides == {}
    assert by_name["hybrid_convex"].overrides == {"fusion_method": "convex"}
    assert {s.group for s in specs} == {"shipped"}
    with_expansion = {s.name: s for s in shipped_specs([RerankProvider.LOCAL], "multi_query")}
    assert with_expansion["hybrid_rrf+multi_query"].overrides == {"query_expansion": "multi_query"}
    assert with_expansion["hybrid_rerank_local+multi_query"].reranker is RerankProvider.LOCAL


# ------------------------------------------------------------------ expansion study (D-025)
def test_expansion_study_runs_every_mode_and_applies_the_guard(
    source: ExpandingSource, settings: Settings
) -> None:
    outcome = evaluate_expansion_dev(source, settings, _queries())
    names = [r.spec.name for r in outcome.runs]
    assert len(names) == 2 * (1 + len(EXPANSION_MODES))
    assert "hybrid_rrf [query_expansion='multi_query']" in names
    d = outcome.decision
    assert set(d.candidates) == set(EXPANSION_MODES)
    assert set(d.guard["multi_query"]) == {"exact_sku", "partial_model"}
    assert all(v == pytest.approx(0.0) for v in d.guard["multi_query"].values())  # never expanded
    assert d.chosen in ("off", *EXPANSION_MODES)
    # identifiers never reach the expander; the semantic and zero-result queries do
    assert set(source.expander.calls) <= {PRODUCTS[0].subcategory, "lawn mower"}
    off = next(r for r in outcome.runs if r.spec.overrides == {"query_expansion": "off"})
    assert off.expansion_calls == 0
    expanded = next(r for r in outcome.runs if r.spec.overrides == {"query_expansion": "hyde"})
    assert expanded.expansion_calls > 0
    assert run_to_json(expanded)["expansion_api_calls"] == expanded.expansion_calls


# ------------------------------------------------------------------ probes (D-028)
REAL_PROBES = Path(__file__).resolve().parents[2] / "data" / "probe_queries.yaml"


def test_the_committed_probe_set_is_valid(default_products: list[Any]) -> None:
    report = check_probes(default_products, REAL_PROBES)
    assert report.ok, report.errors
    kinds = [p.kind for p in report.probes]
    assert kinds.count("zero_result") == 30
    assert sum(1 for p in report.probes if p.hard) == 15
    assert kinds.count("negation") >= 5
    assert kinds.count("price") >= 5


def test_probe_validator_catches_problems(tmp_path: Path, default_products: list[Any]) -> None:
    path = tmp_path / "probes.yaml"
    path.write_text(
        "- {id: a, query: comfy sofa, kind: zero_result}\n"  # names a catalog subcategory
        "- {id: b, query: x, kind: negation}\n"  # labels missing
        "- id: c\n  query: cheap kettle under 10\n  kind: price\n  constraint: {max_price: 10}\n"
        "  labels: [{grade: 2, where: {subcategory: kettles}}]\n"  # labels break the constraint
        "- {id: a, query: lawn chair, kind: zero_result}\n",  # duplicate id
        encoding="utf-8",
    )
    report = check_probes(default_products, path, golden_queries=["lawn chair"])
    text = " | ".join(report.errors)
    assert "matches ['sofas']" in text
    assert "negation probes need labels" in text
    assert "violate the constraint" in text
    assert "duplicate id 'a'" in text
    assert "duplicates a golden query" in text


def test_parse_reports_missing_file(tmp_path: Path) -> None:
    probes, errors = parse_probes(tmp_path / "missing.yaml")
    assert probes == []
    assert "not found" in errors[0]


def test_probe_evaluation_summaries(source: ExpandingSource, settings: Settings) -> None:
    sofa = next(p for p in PRODUCTS if p.subcategory == "sofas")
    probes = [
        ProbeQuery(id="z", query="lawn mower", kind="zero_result"),
        ProbeQuery(id="h", query="leather wallet", kind="zero_result", hard=True),
        ProbeQuery.model_validate({"id": "n", "query": "sofa that is not leather",
                                   "kind": "negation",
                                   "labels": [{"grade": 2, "where": {"subcategory": "sofas"}}]}),
        ProbeQuery.model_validate({"id": "p", "query": f"sofa under {sofa.price + 1:.0f}",
                                   "kind": "price", "constraint": {"max_price": sofa.price + 1},
                                   "labels": [{"grade": 2, "where": {
                                       "subcategory": "sofas", "price__lte": sofa.price + 1}}]}),
    ]  # fmt: skip
    runs = evaluate_probes(source, settings, probes, PRODUCTS, [RerankProvider.LOCAL],
                           expansion="multi_query")  # fmt: skip
    names = [r["name"] for r in runs]
    assert names == [s.name for s in probe_specs([RerankProvider.LOCAL], "multi_query")]
    shipped = runs[0]
    assert shipped["counts"] == {"zero_result": 2, "zero_result_hard": 1, "negation": 1, "price": 1}
    assert shipped["price_satisfaction@5"] == pytest.approx(1.0)  # the parser applied the price
    unparsed = next(r for r in runs if "parse_query_filters" in r["name"])
    assert unparsed["price_satisfaction@5"] is not None
    hybrid = next(r for r in runs if r["name"] == "hybrid_rrf")
    assert hybrid["zero_weak_rate"] is None  # no rerank score, no abstention


# ------------------------------------------------------------------ CIs and the report
def test_bootstrap_ci_is_deterministic_and_brackets_the_mean() -> None:
    values = [0.0, 0.5, 1.0, 1.0, 0.25, 0.75] * 5
    low, high = bootstrap_ci(values)
    assert bootstrap_ci(values) == (low, high)
    assert low < sum(values) / len(values) < high
    assert bootstrap_ci([0.7] * 10) == pytest.approx((0.7, 0.7))
    assert bootstrap_ci([]) == (0.0, 0.0)


def _run(name: str, mode: str, ndcgs: list[float], **over: Any) -> dict[str, Any]:
    overall = {m: sum(ndcgs) / len(ndcgs) for m in ("hit@1", "hit@5", "mrr@10", "ndcg@10",
                                                    "recall@50")}  # fmt: skip
    return {
        "name": name, "mode": mode, "overrides": over, "reranker": None, "overall": overall,
        "per_type": {"semantic": {**overall, "n": float(len(ndcgs))}},
        "per_query": [{"query_id": f"q{i}", "ndcg@10": v} for i, v in enumerate(ndcgs)],
        "latency_ms": {"total": {"p50": 1.0, "p95": 2.0}}, "not_reranked": None,
        "cohere_api_calls": 0,
    }  # fmt: skip


def test_config_labels_name_fusion_stemming_and_expansion() -> None:
    settings = {"fusion_method": "rrf", "bm25_stemming": False, "query_expansion": "off"}
    assert config_label(_run("a", "hybrid", [1.0]), settings) == "rrf, stemming off"
    assert config_label(_run("b", "hybrid_rerank", [1.0], fusion_method="convex",
                             bm25_stemming=True), settings) == "convex, stemming on"  # fmt: skip
    assert config_label(_run("c", "dense", [1.0]), settings) == "-"
    assert (config_label(_run("d", "hybrid", [1.0], query_expansion="hyde"), settings)
            == "rrf, stemming off, expansion hyde")  # fmt: skip


def test_render_includes_every_new_section() -> None:
    settings = {"fusion_method": "rrf", "bm25_stemming": False, "query_expansion": "off",
                "query_expansion_model": "claude-sonnet-5-5", "query_expansion_n": 3}  # fmt: skip
    rrf = _run("hybrid_rrf", "hybrid", [0.9, 0.8, 1.0, 0.7] * 5)
    rerank = _run("hybrid_rerank_local", "hybrid_rerank", [1.0, 0.9, 1.0, 0.9] * 5)
    rerank["zero_result"] = None
    shipped = {"created": "now", "settings": settings, "thresholds": {}, "runs": [rrf, rerank]}
    expansion = {
        "settings": settings,
        "decision": {"deciding_run": "hybrid_rrf", "default_score": 0.8,
                     "candidates": {"multi_query": 0.85}, "chosen": "multi_query",
                     "guard": {"multi_query": {"exact_sku": 0.0}}, "reason": "dev ndcg@10 +0.05"},
        "runs": [{**rrf, "expansion_api_calls": 12}],
    }  # fmt: skip
    probes = {"runs": [{
        "name": "hybrid_rerank_local", "zero_weak_rate": 0.9, "zero_clear_weak_rate": 1.0,
        "zero_hard_weak_rate": 0.8, "answerable_weak_rate": 0.2, "negation_ndcg@10": 0.5,
        "price_ndcg@10": 0.7, "price_satisfaction@5": 1.0,
        "counts": {"zero_result": 30, "zero_result_hard": 15, "negation": 6, "price": 6},
    }]}  # fmt: skip
    text = render(None, None, shipped, expansion, probes)
    assert "Shipped defaults on the test split (post-hoc, D-029)" in text
    assert "| hybrid_rrf | rrf, stemming off |" in text
    assert "hybrid_rerank_local minus hybrid_rrf" in text
    assert "95% CI" in text
    assert "chose `multi_query`" in text
    assert "Probe set (data/probe_queries.yaml" in text
    assert "| hybrid_rerank_local | 0.900 | 1.000 | 0.800 | 0.200 |" in text


def test_reranked_rows_report_the_paired_difference() -> None:
    a = _run("hybrid_rerank_local", "hybrid_rerank", [1.0] * 20)
    b = _run("hybrid_rrf", "hybrid", [0.5] * 20)
    text = render(None, None, {"created": "now", "settings": {}, "thresholds": {}, "runs": [b, a]})
    assert "| hybrid_rerank_local minus hybrid_rrf | +0.500 | +0.500 to +0.500 | yes |" in text
    assert SearchMode.HYBRID.value in text  # sanity: the run modes survive rendering
