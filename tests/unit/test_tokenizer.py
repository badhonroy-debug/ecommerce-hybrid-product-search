from __future__ import annotations

import pytest

from shopsearch.models import Product
from shopsearch.text.normalize import normalize_text
from shopsearch.text.tokenizer import light_stem, product_tokens, tokenize


def test_sku_kept_whole_and_split() -> None:
    assert tokenize("BRD-ELE-10442") == ["brd-ele-10442", "brd", "ele", "10442"]


def test_model_number_whole_parts_and_joined() -> None:
    assert tokenize("MX-400") == ["mx-400", "mx", "400", "mx400"]
    assert tokenize("mx400 mouse") == ["mx400", "mouse"]
    assert tokenize("mx 400") == ["mx", "400"]


@pytest.mark.parametrize(
    "text", ["27 inch", "27-inch", '27"', "27 inches", "27”", "27''", "27 Inch", "27in"]
)
def test_inch_units_normalize(text: str) -> None:
    assert tokenize(text) == ["27in"]


def test_units_inside_sentences() -> None:
    assert tokenize('Fits a 16-inch notebook and 27" screens') == [
        "fits", "16in", "notebook", "27in", "screens",
    ]  # fmt: skip
    assert normalize_text("comes in 3 colors") == "comes in 3 colors"  # "in" without a number


def test_stopwords_removed_but_never_tokens_with_digits() -> None:
    assert tokenize("the mouse for a desk") == ["mouse", "desk"]
    assert tokenize("for 2 the 4k") == ["2", "4k"]
    assert tokenize("the of and") == []


def test_hyphenated_words_and_possessives() -> None:
    assert tokenize("Noise-Cancelling") == ["noise-cancelling", "noise", "cancelling"]
    assert tokenize("Stridewell's mat") == ["stridewell", "mat"]


def test_decimals_unicode_and_punctuation() -> None:
    assert tokenize("1.5L kettle") == ["1.5l", "kettle"]
    assert tokenize("Café ☕ mug!!") == ["café", "mug"]
    assert tokenize("?!...") == []
    assert tokenize("") == []


def test_stemming_is_opt_in_and_alphabetic_only() -> None:
    assert tokenize("travel mugs") == ["travel", "mugs"]
    assert tokenize("travel mugs", stemming=True) == ["travel", "mug"]
    assert light_stem("batteries") == "battery"
    assert light_stem("boxes") == "box"
    assert light_stem("glass") == "glass"
    assert light_stem("4ks") == "4ks"
    assert tokenize("MX-400s", stemming=True)[0] == "mx-400s"


def test_product_tokens_cover_all_text_fields() -> None:
    product = Product(
        product_id="P1",
        sku="NRD-ELE-10442",
        title="Nordwave MX-400 Wireless Mouse",
        brand="Nordwave",
        category="computer accessories",
        subcategory="mice",
        price=29.99,
        currency="USD",
        rating=4.5,
        review_count=1,
        in_stock=True,
        attributes={"model": "MX-400", "color": "black", "wireless": True, "dpi": 1600},
        description="Glides on any desk.",
        tags=["mice", "silent"],
    )
    tokens = product_tokens(product)
    assert {
        "nordwave",
        "mx400",
        "accessories",
        "mice",
        "black",
        "1600",
        "silent",
        "glides",
    } <= tokens
    assert "true" not in tokens  # boolean attribute values are not text
    # SKU is indexed whole + parts (SPEC §6) so a near-miss SKU finds same brand/category items
    assert {"nrd-ele-10442", "nrd", "ele", "10442"} <= tokens
