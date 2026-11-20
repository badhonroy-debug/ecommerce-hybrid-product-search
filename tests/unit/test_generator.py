from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable

import pytest

from shopsearch import service
from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog, to_price, with_article
from shopsearch.data.vocab import BRANDS, CATEGORY_CODES, SUBCATEGORIES, SUBCATEGORY_BY_KEY
from shopsearch.models import SKU_PATTERN, Product

_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


# ------------------------------------------------------------------ determinism
def test_same_seed_gives_byte_identical_files(
    make_settings: Callable[..., Settings], tmp_path_factory: pytest.TempPathFactory
) -> None:
    reports = []
    for name in ("a", "b"):
        out = tmp_path_factory.mktemp(name)
        settings = make_settings(
            catalog_path=out / "catalog.jsonl", golden_path=out / "golden.jsonl"
        )
        reports.append(service.generate_data(settings, size=300, seed=7))
    a, b = reports
    assert a.catalog_sha256 == b.catalog_sha256
    assert a.golden_sha256 == b.golden_sha256
    assert a.catalog_path.read_bytes() == b.catalog_path.read_bytes()
    assert a.golden_path.read_bytes() == b.golden_path.read_bytes()


def test_files_use_lf_line_endings(make_settings: Callable[..., Settings]) -> None:
    report = service.generate_data(make_settings(), size=20, seed=1)
    data = report.catalog_path.read_bytes()
    assert b"\r\n" not in data
    assert data.endswith(b"\n")


def test_different_seed_gives_different_catalog() -> None:
    assert generate_catalog(200, 1) != generate_catalog(200, 2)


@pytest.mark.parametrize("size", [0, 1, 2, 7, 200])
def test_exact_size(size: int) -> None:
    assert len(generate_catalog(size, 42)) == size


def test_negative_size_rejected() -> None:
    with pytest.raises(ValueError, match="size"):
        generate_catalog(-1, 42)


# ------------------------------------------------------------------ vocabulary (SPEC §4)
def test_vocabulary_shape() -> None:
    assert 15 <= len(BRANDS) <= 25
    assert 6 <= len(CATEGORY_CODES) <= 8
    assert len({b.name for b in BRANDS}) == len(BRANDS)
    assert len({b.code for b in BRANDS}) == len(BRANDS)
    per_category: dict[str, int] = defaultdict(int)
    for sub in SUBCATEGORIES:
        per_category[sub.category] += 1
        assert sub.category in CATEGORY_CODES
    assert all(n >= 3 for n in per_category.values())
    for category in CATEGORY_CODES:
        assert any(category in b.categories for b in BRANDS), category


# ------------------------------------------------------------------ catalog properties
def test_ids_and_skus_unique_and_well_formed(default_products: list[Product]) -> None:
    ids = [p.product_id for p in default_products]
    skus = [p.sku for p in default_products]
    assert len(set(ids)) == len(ids)
    assert len(set(skus)) == len(skus)
    brand_codes = {b.name: b.code for b in BRANDS}
    for p in default_products:
        assert SKU_PATTERN.match(p.sku)
        brand_code, category_code, _ = p.sku.split("-")
        assert brand_code == brand_codes[p.brand]
        assert category_code == CATEGORY_CODES[p.category]


def test_all_brands_and_categories_used(default_products: list[Product]) -> None:
    assert {p.brand for p in default_products} == {b.name for b in BRANDS}
    assert {p.category for p in default_products} == set(CATEGORY_CODES)
    brands = {b.name: b for b in BRANDS}
    for p in default_products:
        assert p.category in brands[p.brand].categories


def test_titles_contain_brand_and_model(default_products: list[Product]) -> None:
    for p in default_products:
        assert p.title.startswith(f"{p.brand} {p.attributes['model']} ")


def test_descriptions_have_two_to_four_sentences(default_products: list[Product]) -> None:
    counts = {len(_SENTENCE_END.findall(p.description)) for p in default_products}
    assert counts <= {2, 3, 4}
    assert counts == {2, 3, 4}  # all lengths actually occur


def test_prices_are_positive_two_decimal(default_products: list[Product]) -> None:
    for p in default_products:
        assert p.price > 0
        assert round(p.price, 2) == p.price
    assert to_price(0.2) == 0.99


def test_one_char_apart_code_style_models_exist(default_products: list[Product]) -> None:
    codes = sorted(
        {str(p.attributes["model"]) for p in default_products if "-" in str(p.attributes["model"])}
    )
    pairs = [
        (a, b)
        for i, a in enumerate(codes)
        for b in codes[i + 1 :]
        if len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1
    ]
    assert len(pairs) >= 10, pairs


def test_variants_share_model_and_differ_in_variant_attribute(
    default_products: list[Product],
) -> None:
    by_model: dict[str, list[Product]] = defaultdict(list)
    for p in default_products:
        by_model[str(p.attributes["model"])].append(p)
    multi = [group for group in by_model.values() if len(group) >= 3]
    assert len(multi) >= 50
    for group in multi:
        variant = SUBCATEGORY_BY_KEY[group[0].subcategory].variant.name
        values = [p.attributes[variant] for p in group]
        assert len(set(values)) == len(values)
        assert len({p.brand for p in group}) == 1


def test_cross_brand_near_duplicates_exist(default_products: list[Product]) -> None:
    brands_by_spec: dict[tuple[object, ...], set[str]] = defaultdict(set)
    for p in default_products:
        variant = SUBCATEGORY_BY_KEY[p.subcategory].variant.name
        spec = tuple(
            sorted((k, str(v)) for k, v in p.attributes.items() if k not in ("model", variant))
        )
        brands_by_spec[(p.subcategory, spec)].add(p.brand)
    assert sum(1 for brands in brands_by_spec.values() if len(brands) >= 2) >= 30


def test_inch_units_appear_in_several_formats(default_products: list[Product]) -> None:
    titles = [p.title for p in default_products if p.subcategory in ("monitors", "desks")]
    assert any(re.search(r'\d+"', t) for t in titles)
    assert any(re.search(r"\d+-inch", t) for t in titles)
    assert any(re.search(r"\d+ inch", t) for t in titles)


def test_synonyms_never_in_titles_or_tags_but_sometimes_in_descriptions(
    default_products: list[Product],
) -> None:
    in_description = 0
    for p in default_products:
        for synonym in SUBCATEGORY_BY_KEY[p.subcategory].synonyms:
            pattern = re.compile(rf"\b{re.escape(synonym)}\b", re.IGNORECASE)
            assert not pattern.search(p.title), (synonym, p.title)
            assert not any(pattern.search(tag) for tag in p.tags), (synonym, p.tags)
            in_description += bool(pattern.search(p.description))
    assert in_description > 100


def test_with_article() -> None:
    assert with_article("premium", "mouse") == "a premium"
    assert with_article("everyday", "kettle") == "an everyday"
    assert with_article("premium", "crew socks") == "premium"
    assert with_article("premium", "glass") == "a premium"
