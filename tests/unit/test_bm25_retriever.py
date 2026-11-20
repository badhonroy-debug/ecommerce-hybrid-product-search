from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rank_bm25 import BM25Okapi

from shopsearch.data.generator import generate_catalog
from shopsearch.errors import IndexMismatchError, IndexMissingError
from shopsearch.models import Product, SearchFilters
from shopsearch.retrieval.bm25_retriever import (
    BM25Retriever,
    TokenizationConfig,
    document_tokens,
    load_corpus,
    save_corpus,
)
from shopsearch.text.query_analyzer import QueryAnalyzer

CONFIG = TokenizationConfig(title_boost=2, brand_boost=2, stemming=False)


def _product(pid: str, title: str, **overrides: Any) -> Product:
    data: dict[str, Any] = {
        "product_id": pid,
        "sku": f"NRD-ELE-{10000 + int(pid[1:])}",
        "title": title,
        "brand": "Nordwave",
        "category": "electronics",
        "subcategory": "headphones",
        "price": 50.0,
        "currency": "USD",
        "rating": 4.0,
        "review_count": 1,
        "in_stock": True,
        "attributes": {"model": "MX-400", "color": "black"},
        "description": "Plain text.",
        "tags": [],
    }
    data.update(overrides)
    return Product(**data)


def _retriever(products: list[Product], config: TokenizationConfig = CONFIG) -> BM25Retriever:
    return BM25Retriever(products, [document_tokens(p, config) for p in products], k1=1.5, b=0.75)


# ------------------------------------------------------------------ rank_bm25 IDF behaviour, pinned
def test_rank_bm25_idf_floor_zero_and_negative_cases() -> None:
    """D-001: the installed BM25Okapi floors negative IDF and has a 0-IDF hole at df = N/2."""
    docs = []
    for i in range(10):
        doc = [f"filler{i}"]
        doc += ["common"] if i < 8 else []  # df 8 of 10 -> negative raw IDF -> floored
        doc += ["half"] if i < 5 else []  # df 5 of 10 -> IDF exactly 0
        doc += ["rare"] if i < 1 else []
        docs.append(doc)
    bm25 = BM25Okapi(docs)
    assert bm25.idf["half"] == 0.0
    assert bm25.idf["common"] == pytest.approx(0.25 * bm25.average_idf)  # epsilon floor
    assert bm25.idf["common"] > 0
    assert bm25.idf["rare"] > bm25.idf["common"]
    assert bm25.get_scores(["half"])[0] == 0.0  # matches, yet scores 0
    single = BM25Okapi([["only", "doc"]])
    assert single.get_scores(["only"])[0] < 0  # every score negative in a 1-doc corpus
    with pytest.raises(ZeroDivisionError):
        BM25Okapi([])


# ------------------------------------------------------------------ candidate rule (D-001)
def test_single_product_catalog_returns_its_product() -> None:
    retriever = _retriever([_product("P1", "Nordwave MX-400 Wireless Headphones")])
    hits = retriever.retrieve(["headphones"], SearchFilters(), 10)
    assert [h.product_id for h in hits] == ["P1"]
    assert hits[0].score < 0  # kept despite the negative score: it shares a token


def test_term_in_exactly_half_the_docs_still_returns_matches() -> None:
    products = [
        _product("P1", "Alpha Speaker"),
        _product("P2", "Alpha Speaker"),
        _product("P3", "Beta Lamp"),
        _product("P4", "Gamma Lamp"),
    ]
    hits = _retriever(products).retrieve(["speaker"], SearchFilters(), 10)
    assert {h.product_id for h in hits} == {"P1", "P2"}


def test_no_shared_token_means_no_candidate() -> None:
    products = [_product("P1", "Alpha Speaker"), _product("P2", "Beta Lamp")]
    assert _retriever(products).retrieve(["zebra"], SearchFilters(), 10) == []
    assert _retriever(products).retrieve([], SearchFilters(), 10) == []


def test_typo_brand_query_matches_via_corrected_token() -> None:
    products = [
        _product("P1", "Nordwave Pro 3S Headphones"),
        _product("P2", "Kelvra Pro 3S Headphones", brand="Kelvra", sku="KLV-ELE-10002"),
    ]
    retriever = _retriever(products)
    analyzer = QueryAnalyzer(
        ["Nordwave", "Kelvra"], max_chars=200, fuzzy_threshold=85, known_terms=retriever.vocabulary
    )
    analysis = analyzer.analyze("nordwav headphnes")
    hits = retriever.retrieve(analysis.bm25_tokens, SearchFilters(), 10)
    assert [h.product_id for h in hits] == ["P1"]  # only via the corrected "nordwave" token


def test_empty_catalog_returns_nothing() -> None:
    assert BM25Retriever([], [], k1=1.5, b=0.75).retrieve(["x"], SearchFilters(), 5) == []


# ------------------------------------------------------------------ ranking, filters, limits
# Ranking tests need a realistic background corpus: in a 2-3 document corpus nearly every term
# is in > N/2 docs, the *average* IDF goes negative, and BM25Okapi's epsilon floor turns
# negative too, so longer documents outrank shorter ones (D-001). Real catalogs don't do that.
_QUERY_WORDS = {"speaker", "speakers", "lamp", "shade"}
BACKGROUND = [
    p for p in generate_catalog(40, 5) if not _QUERY_WORDS & set(document_tokens(p, CONFIG))
]


def test_background_corpus_has_positive_average_idf() -> None:
    probe = _retriever([_product("P1", "Speaker"), *BACKGROUND])
    assert probe._bm25 is not None
    assert probe._bm25.average_idf > 0


def test_filters_mask_before_top_k() -> None:
    products = [
        _product("P1", "Speaker Speaker Speaker", price=500.0),  # best match, filtered out
        _product("P2", "Speaker", price=40.0),
        _product("P3", "Speaker Lamp", price=45.0),
        *BACKGROUND,
    ]
    unfiltered = _retriever(products).retrieve(["speaker"], SearchFilters(), 1)
    assert [h.product_id for h in unfiltered] == ["P1"]
    hits = _retriever(products).retrieve(["speaker"], SearchFilters(max_price=100), 1)
    assert [h.product_id for h in hits] == ["P2"]  # filter applied before taking top-1


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (SearchFilters(brand="kelvra"), {"P2"}),
        (SearchFilters(category="furniture"), {"P3"}),
        (SearchFilters(min_price=60), {"P2", "P3"}),
        (SearchFilters(in_stock=False), {"P3"}),
        (SearchFilters(min_rating=4.5), {"P2"}),
        (SearchFilters(brand="Kelvra", in_stock=False), set()),
    ],
)
def test_every_filter_is_respected(filters: SearchFilters, expected: set[str]) -> None:
    products = [
        _product("P1", "Speaker"),
        _product("P2", "Speaker", brand="Kelvra", sku="KLV-ELE-10002", price=70.0, rating=4.8),
        _product("P3", "Speaker", category="furniture", price=90.0, in_stock=False),
    ]
    hits = _retriever(products).retrieve(["speaker"], filters, 10)
    assert {h.product_id for h in hits} == expected


def test_ranks_start_at_one_and_ties_break_by_product_id() -> None:
    products = [_product(f"P{i}", "Speaker") for i in (3, 1, 2)]
    hits = _retriever(products).retrieve(["speaker"], SearchFilters(), 10)
    assert [(h.product_id, h.rank) for h in hits] == [("P1", 1), ("P2", 2), ("P3", 3)]
    assert len({h.score for h in hits}) == 1


def test_limit_and_duplicate_query_tokens() -> None:
    products = [_product(f"P{i}", "Speaker") for i in range(1, 6)]
    retriever = _retriever(products)
    assert len(retriever.retrieve(["speaker"], SearchFilters(), 2)) == 2
    assert retriever.retrieve(["speaker", "speaker"], SearchFilters(), 5) == retriever.retrieve(
        ["speaker"], SearchFilters(), 5
    )


def test_title_and_brand_boosts_repeat_tokens() -> None:
    product = _product("P1", "Speaker", description="Loud.")
    tokens = document_tokens(
        product, TokenizationConfig(title_boost=3, brand_boost=2, stemming=False)
    )
    assert tokens.count("speaker") == 3
    assert tokens.count("nordwave") == 2
    assert tokens.count("loud") == 1
    assert {"nrd-ele-10001", "nrd", "ele", "10001", "headphones", "black", "mx400"} <= set(tokens)
    plain = document_tokens(
        product, TokenizationConfig(title_boost=1, brand_boost=1, stemming=False)
    )
    assert plain.count("speaker") == 1


def test_boost_changes_ranking() -> None:
    title_hit = _product("P1", "Lamp", description="Plain text.")
    desc_hit = _product("P2", "Shade", description="Lamp lamp.")
    flat = TokenizationConfig(title_boost=1, brand_boost=1, stemming=False)
    boosted = TokenizationConfig(title_boost=3, brand_boost=1, stemming=False)
    assert (
        _retriever([title_hit, desc_hit, *BACKGROUND], boosted)
        .retrieve(["lamp"], SearchFilters(), 1)[0]
        .product_id
        == "P1"
    )
    assert (
        _retriever([title_hit, desc_hit, *BACKGROUND], flat)
        .retrieve(["lamp"], SearchFilters(), 1)[0]
        .product_id
        == "P2"
    )


# ------------------------------------------------------------------ JSON corpus
def test_corpus_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "corpus.json"
    save_corpus(path, ["P1", "P2"], [["a", "b"], ["c"]], CONFIG)
    assert load_corpus(path) == (["P1", "P2"], [["a", "b"], ["c"]], CONFIG)
    assert json.loads(path.read_text(encoding="utf-8"))["format_version"] == 1


def test_corpus_missing_or_bad(tmp_path: Path) -> None:
    with pytest.raises(IndexMissingError, match="shopsearch index"):
        load_corpus(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format_version": 99}), encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="--rebuild"):
        load_corpus(bad)
    short = tmp_path / "short.json"
    save_corpus(short, ["P1", "P2"], [["a"]], CONFIG)
    with pytest.raises(IndexMismatchError, match="corrupt"):
        load_corpus(short)
