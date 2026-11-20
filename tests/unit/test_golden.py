from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from shopsearch.data.generator import generate_catalog
from shopsearch.data.golden import (
    GENERATED_COUNTS,
    GoldenBuild,
    generate_golden,
    load_handwritten,
    make_typo,
)
from shopsearch.data.labels import rule_matches
from shopsearch.errors import GoldenValidationError
from shopsearch.models import ZERO_RESULT_TYPES, Product, QueryType
from shopsearch.retrieval.filters import product_matches
from tests.conftest import HANDWRITTEN_PATH


def _by_id(products: list[Product]) -> dict[str, Product]:
    return {p.product_id: p for p in products}


# --------------------------------------------------- set-level requirements (SPEC §5)
def test_size_and_balance(default_golden: GoldenBuild) -> None:
    queries = default_golden.queries
    assert len(queries) >= 80
    counts = Counter(q.query_type for q in queries)
    assert set(counts) == set(QueryType)
    # spelling_variant and zero_result_hard were split out of typo / zero_result on review
    # (DECISIONS D-014); the core types keep >= 10 queries, zero-result variants >= 10 combined.
    small = {QueryType.SPELLING_VARIANT, QueryType.ZERO_RESULT, QueryType.ZERO_RESULT_HARD}
    assert min(n for t, n in counts.items() if t not in small) >= 10
    assert counts[QueryType.ZERO_RESULT] + counts[QueryType.ZERO_RESULT_HARD] >= 10
    assert counts[QueryType.SPELLING_VARIANT] >= 1
    generated = sum(1 for q in queries if q.query_id.startswith("g-"))
    assert 0.4 <= generated / len(queries) <= 0.6  # about half generated, half hand-written


def test_no_handwritten_query_skipped_on_default_catalog(default_golden: GoldenBuild) -> None:
    assert default_golden.skipped == []


def test_split_is_stratified(default_golden: GoldenBuild) -> None:
    for query_type in QueryType:
        splits = Counter(q.split for q in default_golden.queries if q.query_type is query_type)
        assert abs(splits["dev"] - splits["test"]) <= 1, (query_type, splits)


def test_ids_unique_and_labels_valid(
    default_products: list[Product], default_golden: GoldenBuild
) -> None:
    ids = [q.query_id for q in default_golden.queries]
    assert len(ids) == len(set(ids))
    known = _by_id(default_products)
    for q in default_golden.queries:
        assert all(pid in known for pid in q.relevant)
        if q.filters is not None:  # labelled products must survive the request filters
            assert all(product_matches(known[pid], q.filters) for pid in q.relevant), q.query_id


def test_no_query_copies_a_title(
    default_products: list[Product], default_golden: GoldenBuild
) -> None:
    titles = [p.title.lower() for p in default_products]
    for q in default_golden.queries:
        text = q.query.lower()
        assert not any(title in text for title in titles), q.query


# ------------------------------------------------------------------ per-type checks
def test_exact_sku_queries(default_products: list[Product], default_golden: GoldenBuild) -> None:
    by_sku = {p.sku: p for p in default_products}
    exact = [q for q in default_golden.queries if q.query_type is QueryType.EXACT_SKU]
    assert len(exact) == GENERATED_COUNTS[QueryType.EXACT_SKU]
    for q in exact:
        assert q.relevant == {by_sku[q.query].product_id: 2}


def test_partial_model_queries(
    default_products: list[Product], default_golden: GoldenBuild
) -> None:
    partial = [q for q in default_golden.queries if q.query_type is QueryType.PARTIAL_MODEL]
    known = _by_id(default_products)
    code_style = 0
    for q in partial:
        models = {str(known[pid].attributes["model"]) for pid in q.relevant}
        assert len(models) == 1
        (model,) = models
        # every product of that model in that subcategory is labelled, and nothing else
        subcategory = known[next(iter(q.relevant))].subcategory
        expected = {
            p.product_id
            for p in default_products
            if p.attributes["model"] == model and p.subcategory == subcategory
        }
        assert set(q.relevant) == expected
        code_style += "-" in model
        assert model.lower().replace("-", "")[:2] in q.query.lower().replace("-", "")
    assert code_style >= 3


def test_brand_category_and_typo_queries(
    default_products: list[Product], default_golden: GoldenBuild
) -> None:
    known = _by_id(default_products)
    brands = {p.brand.lower() for p in default_products}
    for q in default_golden.queries:
        if q.query_type not in (QueryType.BRAND_CATEGORY, QueryType.TYPO):
            continue
        pairs = {(known[pid].brand, known[pid].subcategory) for pid in q.relevant}
        assert len(pairs) == 1
        if q.query_type is QueryType.TYPO:
            assert q.query.split()[0] not in brands or q.query_id.startswith("h-")


def test_filtered_queries_have_filters(default_golden: GoldenBuild) -> None:
    for q in default_golden.queries:
        if q.query_type is QueryType.FILTERED:
            assert q.filters is not None
            assert not q.filters.is_empty()


def test_zero_result_queries_have_no_labels(default_golden: GoldenBuild) -> None:
    zero = [q for q in default_golden.queries if q.query_type in ZERO_RESULT_TYPES]
    assert {q.query_type for q in zero} == set(ZERO_RESULT_TYPES)
    assert all(not q.relevant for q in zero)


def test_handwritten_labels_follow_their_rules(default_products: list[Product]) -> None:
    golden = generate_golden(default_products, 42, load_handwritten(HANDWRITTEN_PATH))
    rules_by_id = {h.id: h.labels for h in load_handwritten(HANDWRITTEN_PATH)}
    known = _by_id(default_products)
    for q in golden.queries:
        if q.query_id in rules_by_id:
            for pid, grade in q.relevant.items():
                grades = [
                    r.grade for r in rules_by_id[q.query_id] if rule_matches(known[pid], r.where)
                ]
                assert max(grades) == grade


# ------------------------------------------------------------------ robustness
@pytest.mark.parametrize("size", [0, 1, 30])
def test_small_catalogs_skip_instead_of_failing(size: int) -> None:
    products = generate_catalog(size, 42)
    golden = generate_golden(products, 42, load_handwritten(HANDWRITTEN_PATH))
    assert all(q.relevant or q.query_type in ZERO_RESULT_TYPES for q in golden.queries)
    if size < 30:
        assert golden.skipped  # most hand-written rules can't match a tiny catalog


def test_golden_is_deterministic(default_products: list[Product]) -> None:
    handwritten = load_handwritten(HANDWRITTEN_PATH)
    assert generate_golden(default_products, 42, handwritten) == generate_golden(
        default_products, 42, handwritten
    )


def test_make_typo() -> None:
    rng = random.Random(0)
    for word in ("nordwave", "headphones", "mice", "thermora"):
        for _ in range(20):
            typo = make_typo(word, rng)
            assert typo != word
            assert typo[0] == word[0]
            assert len(word) - 1 <= len(typo) <= len(word)
    assert make_typo("abc", rng) == "abc"


# ------------------------------------------------------------------ hand-written file validation
def _yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "hand.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_handwritten_validation_collects_problems(tmp_path: Path) -> None:
    path = _yaml(
        tmp_path,
        """
- {id: a, query: lawn mower, type: zero_result, split: dev, labels: [{grade: 2, where: {brand: X}}]}
- {id: b, query: couch, type: synonym, split: dev}
- {id: c, query: couch, type: synonym, split: dev, labels: [{grade: 3, where: {brand: K}}]}
- {id: d, query: couch, type: synonym, split: dev, labels: [{grade: 2, where: {brand: K}}]}
- {id: d, query: sofa, type: synonym, split: test, labels: [{grade: 2, where: {brand: K}}]}
- {id: e, query: sofa, type: synonym, split: x, labels: [{grade: 2, where: {brand: K}}]}
- {id: f, query: sofa, type: synonym, labels: [{grade: 2, where: {brand: K}}]}
""",
    )
    with pytest.raises(GoldenValidationError) as info:
        load_handwritten(path)
    errors = info.value.details["errors"]
    assert isinstance(errors, list)
    text = "\n".join(errors)
    assert "entry 1" in text
    assert "zero_result" in text
    assert "entry 2" in text
    assert "at least one label rule" in text
    assert "entry 3" in text
    assert "duplicate id 'd'" in text
    assert "entry 6 (e): split" in text  # invalid split value
    assert "entry 7 (f): split: Field required" in text  # missing split


@pytest.mark.parametrize(
    ("content", "message"),
    [("- [unclosed", "invalid YAML"), ("a: 1", "expected a list")],
)
def test_handwritten_bad_files(tmp_path: Path, content: str, message: str) -> None:
    with pytest.raises(GoldenValidationError, match=message):
        load_handwritten(_yaml(tmp_path, content))
    with pytest.raises(GoldenValidationError, match="not found"):
        load_handwritten(tmp_path / "missing.yaml")
