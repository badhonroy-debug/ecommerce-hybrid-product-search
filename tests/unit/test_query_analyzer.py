from __future__ import annotations

import pytest

from shopsearch.errors import EmptyQueryError, PunctuationOnlyQueryError, QueryTooLongError
from shopsearch.text.query_analyzer import QueryAnalyzer, clean_query

BRANDS = ["Nordwave", "Kelvra", "Auralis", "Stridewell", "Glowmere"]


def _analyzer(
    threshold: float = 85, known: set[str] | None = None, max_chars: int = 200
) -> QueryAnalyzer:
    return QueryAnalyzer(
        BRANDS, max_chars=max_chars, fuzzy_threshold=threshold, known_terms=known or set()
    )


# ------------------------------------------------------------------ validation (SPEC §7)
def test_clean_strips_control_chars_and_collapses_whitespace() -> None:
    assert clean_query("  wireless\t\n mouse\x00​  ", 200) == "wireless mouse"


@pytest.mark.parametrize("text", ["", "   ", "\t\n", "\x00\x01"])
def test_empty_queries_rejected(text: str) -> None:
    with pytest.raises(EmptyQueryError):
        clean_query(text, 200)


def test_too_long_rejected_after_cleaning() -> None:
    assert clean_query("a" * 10 + "   ", 10) == "a" * 10
    with pytest.raises(QueryTooLongError, match="11 characters; the limit is 10"):
        clean_query("a" * 11, 10)


@pytest.mark.parametrize("text", ["?!?", "...", "--- ***", "☕☕"])
def test_punctuation_or_emoji_only_rejected(text: str) -> None:
    with pytest.raises(PunctuationOnlyQueryError):
        clean_query(text, 200)


def test_unicode_and_emoji_inside_a_query_are_fine() -> None:
    analysis = _analyzer().analyze("café ☕ travel mug")
    assert analysis.tokens == ["café", "travel", "mug"]


# ------------------------------------------------------------------ SKU detection
@pytest.mark.parametrize("text", ["NRD-ELE-10442", "nrd-ele-10442", "  Nrd-Ele-10442 "])
def test_sku_detected_case_insensitively(text: str) -> None:
    assert _analyzer().analyze(text).sku == "NRD-ELE-10442"


@pytest.mark.parametrize("text", ["NRD-ELE-1044", "NRD-ELE-10442 mouse", "MX-400", "10442"])
def test_non_sku_queries(text: str) -> None:
    assert _analyzer().analyze(text).sku is None


def test_digits_only_query_is_searchable() -> None:
    assert _analyzer().analyze("400").bm25_tokens == ["400"]


# ------------------------------------------------------------------ fuzzy brand correction
def test_typo_brand_adds_corrected_token_and_keeps_original() -> None:
    analysis = _analyzer().analyze("nordwav headphnes")
    assert analysis.bm25_tokens == ["nordwav", "headphnes", "nordwave"]
    assert analysis.corrections == ["showing results for nordwave"]
    (correction,) = analysis.brand_corrections
    assert correction.original == "nordwav"
    assert correction.score > 90


def test_correction_respects_threshold() -> None:
    assert _analyzer(threshold=95).analyze("nordwav").brand_corrections == []
    assert _analyzer(threshold=85).analyze("aurlais speakers").corrections == [
        "showing results for auralis"
    ]


def test_exact_brand_and_known_catalog_words_are_not_corrected() -> None:
    assert _analyzer().analyze("Nordwave mouse").brand_corrections == []
    # a word that exists in the catalog vocabulary stays as typed, even if close to a brand
    assert _analyzer(known={"nordwav"}).analyze("nordwav").brand_corrections == []
    assert _analyzer().analyze("nordwav").brand_corrections != []


def test_short_and_numeric_tokens_are_never_corrected() -> None:
    assert _analyzer(threshold=50).analyze("kel 400").brand_corrections == []


def test_stemming_applies_to_bm25_tokens_only() -> None:
    analyzer = QueryAnalyzer(BRANDS, max_chars=200, fuzzy_threshold=85, stemming=True)
    analysis = analyzer.analyze("nordwav mugs")
    assert analysis.tokens == ["nordwav", "mugs"]
    assert analysis.bm25_tokens == ["nordwav", "mug", "nordwave"]
