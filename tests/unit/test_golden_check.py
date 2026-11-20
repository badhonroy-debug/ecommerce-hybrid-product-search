from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from shopsearch import cli
from shopsearch.data.generator import generate_catalog
from shopsearch.data.golden import (
    Draft,
    GoldenBuild,
    assign_handwritten_splits,
    golden_drafts,
    load_handwritten,
    model_style,
)
from shopsearch.data.golden_check import GoldenCheckReport, check_golden
from shopsearch.data.labels import LabelRule
from shopsearch.data.loader import write_jsonl
from shopsearch.data.vocab import QUERY_SYNONYMS, SUBCATEGORY_BY_KEY
from shopsearch.models import Product, QueryType, SearchFilters
from shopsearch.text.tokenizer import product_tokens, tokenize
from tests.conftest import DEFAULT_SEED, HANDWRITTEN_PATH

runner = CliRunner()


def _product(pid: str, **overrides: Any) -> Product:
    data: dict[str, Any] = {
        "product_id": pid,
        "sku": f"NRD-ELE-{10000 + int(pid[1:])}",
        "title": "Nordwave Pro 3S Wireless Headphones",
        "brand": "Nordwave",
        "category": "electronics",
        "subcategory": "headphones",
        "price": 99.99,
        "currency": "USD",
        "rating": 4.5,
        "review_count": 5,
        "in_stock": True,
        "attributes": {"model": "Pro 3S", "wireless": True, "battery_hours": 30, "size": "32"},
        "description": "Great sound for the commute.",
        "tags": ["headphones"],
    }
    data.update(overrides)
    return Product(**data)


def _draft(qid: str, rules: list[dict[str, Any]], **kw: Any) -> Draft:
    defaults: dict[str, Any] = {
        "query": "wireless headphones",
        "query_type": QueryType.ATTRIBUTE,
        "source": "handwritten",
        "split": "dev",
    }
    defaults.update(kw)
    return Draft(
        query_id=qid,
        rules=tuple(LabelRule(grade=r.pop("grade", 2), where=r) for r in rules),
        **defaults,
    )


def _errors(report: GoldenCheckReport, qid: str | None = None) -> list[str]:
    return [i.message for i in report.issues if i.level == "error" and i.query_id == qid]


PRODUCTS = [_product("P1"), _product("P2", attributes={"model": "Pro 3X", "wireless": False})]


# ------------------------------------------------------------------ rule validation
def test_unknown_attribute_key_in_subcategory() -> None:
    report = check_golden(
        PRODUCTS, [_draft("q", [{"subcategory": "headphones", "attributes.noise": True}])]
    )
    assert any("attribute 'noise' is not used by headphones" in m for m in _errors(report, "q"))


def test_value_types_numbers_numeric_strings_exact() -> None:
    drafts = [
        _draft("num", [{"subcategory": "headphones", "attributes.battery_hours": 30.0}]),
        _draft("str", [{"subcategory": "headphones", "attributes.size": 32}]),
        _draft("bool", [{"subcategory": "headphones", "attributes.wireless": 1}]),
        _draft("missing", [{"subcategory": "headphones", "attributes.battery_hours": 99}]),
    ]
    report = check_golden(PRODUCTS, drafts)
    assert _errors(report, "num") == []  # 30.0 == 30
    assert any("32 (int) does not occur" in m and "'32' (str)" in m for m in _errors(report, "str"))
    assert any("does not occur" in m for m in _errors(report, "bool"))
    assert any("99 (int) does not occur" in m for m in _errors(report, "missing"))


def test_unknown_brand_suggests_and_filters_checked() -> None:
    drafts = [
        _draft("b", [{"brand": "Nordwav"}]),
        _draft("f", [{"subcategory": "headphones"}], filters=SearchFilters(brand="Acme")),
    ]
    report = check_golden(PRODUCTS, drafts)
    assert any("did you mean ['Nordwave']" in m for m in _errors(report, "b"))
    assert any("filter brand='Acme'" in m for m in _errors(report, "f"))


def test_numeric_operator_on_non_numeric_attribute() -> None:
    report = check_golden(
        PRODUCTS, [_draft("q", [{"subcategory": "headphones", "attributes.size__gte": 3}])]
    )
    assert any("not numeric" in m for m in _errors(report, "q"))


# ------------------------------------------------------------------ label checks
def test_rule_counts_unanswerable_and_zero_match_warning() -> None:
    strict = {
        "grade": 2,
        "subcategory": "headphones",
        "attributes.battery_hours": 30,
        "attributes.wireless": False,
    }
    loose = {"grade": 1, "subcategory": "headphones"}
    draft = _draft("q", [strict, loose], filters=SearchFilters(max_price=500))
    report = check_golden(PRODUCTS, [draft])
    (q,) = report.queries
    assert [r.matches for r in q.rules] == [0, 2]
    assert (q.grade2, q.grade1) == (0, 2)
    assert any("unanswerable" in m for m in _errors(report, "q"))
    assert any(i.level == "warning" and "matches 0 products" in i.message for i in report.issues)


def test_rule_counts_respect_request_filters() -> None:
    draft = _draft("q", [{"subcategory": "headphones"}], filters=SearchFilters(max_price=10))
    report = check_golden(PRODUCTS, [draft])
    assert report.queries[0].rules[0].matches == 0


def test_broad_queries_are_info_only() -> None:
    products = [_product(f"P{i}") for i in range(1, 30)]
    report = check_golden(products, [_draft("q", [{"subcategory": "headphones"}])])
    assert not report.has_errors
    assert any(i.level == "info" and "broad: 29" in i.message for i in report.issues)


def test_synonym_terms_counted_and_leaks_are_errors() -> None:
    products = [
        _product("P1", description="Comfy earphones for travel."),
        _product("P2"),
        _product("P3", subcategory="speakers", description="Pairs with earphones."),
    ]
    draft = _draft(
        "s", [{"subcategory": "headphones"}], query="earphones", query_type=QueryType.SYNONYM
    )
    report = check_golden(products, [draft])
    (term,) = report.queries[0].terms
    assert (term.term, term.catalog_docs, term.target_docs, term.targets) == ("earphones", 2, 1, 2)
    assert any("'earphones' appears in 1 of 2" in m for m in _errors(report, "s"))


def test_synonym_key_terms_exclude_canonical_and_rule_words() -> None:
    draft = _draft(
        "s",
        [{"subcategory": "sunscreens", "attributes.spf": 50}],
        query="sunblock spf 50 sunscreen",
        query_type=QueryType.SYNONYM,
    )
    sunscreen = _product("P1", subcategory="sunscreens", attributes={"model": "Aria 2", "spf": 50})
    report = check_golden([sunscreen], [draft])
    assert [t.term for t in report.queries[0].terms] == ["sunblock"]


# ------------------------------------------------------------------ spelling variants
def _hoodie(pid: str, color: str, description: str = "Soft and warm.") -> Product:
    return _product(
        pid,
        title=f"Driftline Oslo 4 {color.title()} Hoodie - Size M",
        brand="Driftline",
        category="apparel",
        subcategory="hoodies",
        attributes={"model": "Oslo 4", "color": color, "size": "M"},
        description=description,
    )


def _spelling(query: str) -> Draft:
    return _draft(
        "v",
        [{"grade": 2, "subcategory": "hoodies", "attributes.color": "gray"},
         {"grade": 1, "subcategory": "hoodies"}],
        query=query,
        query_type=QueryType.SPELLING_VARIANT,
    )  # fmt: skip


def test_spelling_variant_counts_and_clean_pass() -> None:
    products = [_hoodie("P1", "gray"), _hoodie("P2", "gray"), _hoodie("P3", "black")]
    report = check_golden(products, [_spelling("grey hoodie")])
    (v,) = report.queries[0].variants
    assert (v.british, v.american) == ("grey", "gray")
    assert (v.british_docs, v.american_docs, v.american_targets, v.targets) == (0, 2, 2, 2)
    assert _errors(report, "v") == []


def test_spelling_variant_british_form_in_catalog_is_an_error() -> None:
    products = [_hoodie("P1", "gray"), _hoodie("P2", "black", "Grey marl cuffs.")]
    report = check_golden(products, [_spelling("grey hoodie")])
    assert any("'grey' occurs in 1 catalog documents" in m for m in _errors(report, "v"))


def test_spelling_variant_american_form_missing_on_target_is_an_error() -> None:
    # grade-2 = every hoodie, but the black one never says "gray"
    draft = _draft(
        "v",
        [{"grade": 2, "subcategory": "hoodies"}],
        query="grey hoodie",
        query_type=QueryType.SPELLING_VARIANT,
    )
    report = check_golden([_hoodie("P1", "gray"), _hoodie("P2", "black")], [draft])
    assert report.queries[0].variants[0].american_targets == 1
    assert any("'gray' is on only 1 of 2 grade-2 targets" in m for m in _errors(report, "v"))


def test_spelling_variant_without_known_british_word_is_an_error() -> None:
    report = check_golden([_hoodie("P1", "gray")], [_spelling("gray hoodie")])
    assert any("no known British spelling" in m for m in _errors(report, "v"))


# ------------------------------------------------------------------ zero-result queries
def _zero(qid: str, query: str, hard: bool = False) -> Draft:
    query_type = QueryType.ZERO_RESULT_HARD if hard else QueryType.ZERO_RESULT
    return Draft(qid, query, query_type, "handwritten", "dev")


def test_zero_result_matching_a_subcategory_is_an_error() -> None:
    drafts = [
        _zero("a", "couch cushions"),  # held-out synonym of sofas
        _zero("b", "sofas for sale", hard=True),  # canonical name, plural
        _zero("c", "lawn mower"),
    ]
    report = check_golden(PRODUCTS, drafts)
    assert report.queries[0].matched_subcategories == ["sofas"]
    assert any("matches catalog subcategory ['sofas']" in m for m in _errors(report, "a"))
    assert any("['sofas']" in m for m in _errors(report, "b"))
    assert _errors(report, "c") == []
    assert report.queries[2].matched_subcategories == []


def test_zero_result_lexical_overlap_is_info_with_counts() -> None:
    report = check_golden(PRODUCTS, [_zero("z", "great dog food")])
    counts = {t.term: t.catalog_docs for t in report.queries[0].terms}
    assert counts == {"great": 2, "dog": 0, "food": 0}
    assert not report.has_errors
    assert any(i.level == "info" and "lexical overlap" in i.message for i in report.issues)


# ------------------------------------------------------------------ set-level checks
def test_duplicates_missing_split_schema_problems_and_type_counts() -> None:
    drafts = [
        _draft("a", [{"subcategory": "headphones"}]),
        _draft("a", [{"subcategory": "headphones"}], split="test"),
        _draft("b", [{"subcategory": "headphones"}], split=None),
    ]
    report = check_golden(PRODUCTS, drafts, ["entry 9 (x): split: Field required"])
    assert "duplicate query id 'a'" in _errors(report, "a")
    assert any("missing or invalid split" in m for m in _errors(report, "b"))
    assert "entry 9 (x): split: Field required" in _errors(report, None)
    assert report.counts == {"attribute": {"dev": 1, "test": 1}}
    assert any(i.level == "warning" and "only 1 test" in i.message for i in report.issues)


# ------------------------------------------------------------------ the real data
def test_default_data_has_no_errors(default_products: list[Product]) -> None:
    drafts = golden_drafts(default_products, DEFAULT_SEED, load_handwritten(HANDWRITTEN_PATH))
    report = check_golden(default_products, drafts)
    errors = [(i.query_id, i.message) for i in report.issues if i.level == "error"]
    assert errors == []


def test_handwritten_splits_match_seeded_assignment() -> None:
    handwritten = load_handwritten(HANDWRITTEN_PATH)
    expected = assign_handwritten_splits([(h.id, h.type) for h in handwritten], DEFAULT_SEED)
    assert {h.id: h.split for h in handwritten} == expected


def test_held_out_synonyms_never_in_their_subcategory_text(default_products: list[Product]) -> None:
    by_sub: dict[str, set[str]] = {}
    for p in default_products:
        by_sub.setdefault(p.subcategory, set()).update(product_tokens(p))
    for key, phrases in QUERY_SYNONYMS.items():
        sub = SUBCATEGORY_BY_KEY[key]
        canonical = set(tokenize(sub.key)) | set(tokenize(sub.noun))
        for phrase in phrases:
            for term in set(tokenize(phrase)) - canonical:
                assert term not in by_sub[key], (key, phrase, term)


@pytest.mark.parametrize(
    ("word", "subcategory"),
    [
        ("couch", "sofas"),
        ("earphones", "headphones"),
        ("notebook", "laptop stands"),
        ("bookcase", "bookshelves"),
        ("sneakers", "running shoes"),
        ("jogging", "running shoes"),
        ("sunblock", "sunscreens"),
    ],
)
def test_requested_synonym_words_absent_from_targets(
    default_products: list[Product], word: str, subcategory: str
) -> None:
    for p in default_products:
        if p.subcategory == subcategory:
            assert word not in product_tokens(p), p.product_id


def test_partial_model_covers_all_model_number_spellings(default_golden: GoldenBuild) -> None:
    texts = [q.query for q in default_golden.queries if q.query_type is QueryType.PARTIAL_MODEL]
    assert any(re.match(r"^[A-Z]{2}-\d{3} ", t) for t in texts)  # MX-400
    assert any(re.match(r"^[a-z]{2}\d{3} ", t) for t in texts)  # mx400
    assert any(re.match(r"^[a-z]{2} \d{3} ", t) for t in texts)  # mx 400
    assert any(re.match(r"^[a-z]{2}-\d{3} ", t) for t in texts)  # mx-400
    assert {model_style(m) for m in ("MX-400", "Pro 3S", "Summit 12")} == {"code", "pro", "line"}


# ------------------------------------------------------------------ CLI
def _cli_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_cache: Path, yaml_text: str
) -> None:
    catalog = tmp_path / "catalog.jsonl"
    write_jsonl(catalog, generate_catalog(200, 42))
    hand = tmp_path / "hand.yaml"
    hand.write_text(yaml_text, encoding="utf-8")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(model_cache))
    monkeypatch.setenv("CATALOG_PATH", str(catalog))
    monkeypatch.setenv("GOLDEN_HANDWRITTEN_PATH", str(hand))


def test_cli_golden_check_ok_exits_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_cache: Path
) -> None:
    _cli_env(
        monkeypatch,
        tmp_path,
        model_cache,
        "- {id: z, query: lawn mower, type: zero_result, split: test}\n",
    )
    result = runner.invoke(cli.app, ["golden", "check"])
    assert "0 error(s)" in result.output, result.output
    assert result.exit_code == 0
    assert "[zero_result | test | handwritten] 'lawn mower'" in result.output
    assert "Queries per type per split" in result.output


def test_cli_golden_check_errors_exit_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_cache: Path
) -> None:
    yaml_text = (
        "- {id: a, query: couch, type: synonym, split: dev,"
        " labels: [{grade: 2, where: {subcategory: sofas, attributes.colour: red}}]}\n"
        "- {id: b, query: sofa, type: synonym}\n"
    )
    _cli_env(monkeypatch, tmp_path, model_cache, yaml_text)
    result = runner.invoke(cli.app, ["golden", "check", "--issues-only"])
    assert result.exit_code == 1
    assert "attribute 'colour' is not used by sofas" in result.output
    assert "split: Field required" in result.output
