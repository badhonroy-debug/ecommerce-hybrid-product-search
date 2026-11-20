"""Deterministic synthetic catalog generator (SPEC §4).

Everything is driven by one ``random.Random(seed)``; no set iteration or hashing affects output,
so the same (size, seed) always yields byte-identical files.

The catalog is built from *model families*: one model (brand, subcategory, model number, fixed
attributes, price, description) emitted in 1-4 variants (color or size). Some families also get
* a sibling model whose model number differs by one character (MX-400 / MX-401), and
* a cross-brand near-duplicate with the same attributes and a similar price,
so exact matching and reranking both have real work to do.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field

from shopsearch.data.vocab import (
    BRANDS,
    CATEGORY_CODES,
    CLOSING_SENTENCES,
    INTRO_TEMPLATES,
    LINE_NAMES,
    MODEL_STYLES,
    PRO_WORDS,
    QUALITY_WORDS,
    SUBCATEGORIES,
    AttrSpec,
    Brand,
    SubcategorySpec,
)
from shopsearch.models import AttributeValue, Product

INCH_FORMATS: tuple[str, ...] = ('{v}-inch', '{v}"', "{v} inch")
VARIANT_COUNTS: tuple[int, ...] = (1, 1, 2, 2, 3, 4)
SIBLING_PROBABILITY = 0.25
CLONE_PROBABILITY = 0.15
IN_STOCK_PROBABILITY = 0.85
_MAX_ATTEMPTS = 1000


def is_falsy(value: AttributeValue) -> bool:
    """False and 0 mean 'absent' for titles, query phrases and description sentences."""
    if isinstance(value, bool):
        return not value
    return isinstance(value, int | float) and value == 0


def fmt(template: str, value: AttributeValue) -> str:
    return template.format(v=value, V=str(value).title())


def with_article(word: str, noun: str) -> str:
    """'a premium' / 'an everyday'; no article before plural nouns ('premium socks')."""
    last = noun.split()[-1]
    if last.endswith("s") and not last.endswith("ss"):
        return word
    return f"{'an' if word[0].lower() in 'aeiou' else 'a'} {word}"


def to_price(raw: float) -> float:
    """Round to a .99 price point, always > 0."""
    return round(max(1.0, float(round(raw))) - 0.01, 2)


@dataclass
class _Family:
    sub: SubcategorySpec
    brand: Brand
    model: str
    attrs: dict[str, AttributeValue]
    price: float


@dataclass
class _CatalogBuilder:
    rng: random.Random
    size: int
    products: list[Product] = field(default_factory=list)
    used_models: set[str] = field(default_factory=set)
    used_sku_numbers: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.brands_for: dict[str, list[Brand]] = {
            category: [b for b in BRANDS if category in b.categories] for category in CATEGORY_CODES
        }

    @property
    def full(self) -> bool:
        return len(self.products) >= self.size

    # -- model numbers -----------------------------------------------------------------------
    def _candidate_code(self, style: str) -> str:
        rng = self.rng
        if style == "code":
            letters = "".join(rng.choices(string.ascii_uppercase, k=2))
            return f"{letters}-{rng.randrange(100, 1000, 10)}"
        if style == "pro":
            return f"{rng.choice(PRO_WORDS)} {rng.randint(2, 9)}{rng.choice(('S', 'X', 'R', ''))}"
        return f"{rng.choice(LINE_NAMES)} {rng.randint(1, 99)}"

    def new_model_code(self, category: str) -> str:
        styles = MODEL_STYLES[category]
        for _ in range(_MAX_ATTEMPTS):
            code = self._candidate_code(self.rng.choice(styles))
            if code not in self.used_models:
                self.used_models.add(code)
                return code
        for _ in range(_MAX_ATTEMPTS * 10):  # pragma: no cover - only for huge catalogs
            code = self._candidate_code("code")
            if code not in self.used_models:
                self.used_models.add(code)
                return code
        raise RuntimeError("model-number space exhausted")  # pragma: no cover

    def one_char_variant(self, code: str) -> str | None:
        """Same model number with its last digit changed (MX-400 -> MX-401)."""
        positions = [i for i, ch in enumerate(code) if ch.isdigit()]
        if not positions:
            return None
        i = positions[-1]
        leading = i == 0 or not code[i - 1].isdigit()  # never create "Pro 0S" or "Oslo 07"
        choices = [d for d in string.digits if d != code[i] and not (d == "0" and leading)]
        self.rng.shuffle(choices)
        for digit in choices:
            candidate = code[:i] + digit + code[i + 1 :]
            if candidate not in self.used_models:
                self.used_models.add(candidate)
                return candidate
        return None

    # -- text ----------------------------------------------------------------------------------
    def title(self, family: _Family, variant_value: AttributeValue) -> str:
        before: list[str] = []
        after: list[str] = []
        for spec in family.sub.attrs:
            value = family.attrs[spec.name]
            if is_falsy(value):
                continue
            if spec.name.endswith("_in"):
                fragment: str | None = fmt(self.rng.choice(INCH_FORMATS), value)
            else:
                fragment = fmt(spec.title, value) if spec.title else None
            if fragment:
                (after if fragment.startswith(("with ", "for ")) else before).append(fragment)
        variant = family.sub.variant
        suffix = fmt(variant.title, variant_value) if variant.title else ""
        words = [family.brand.name, family.model, *before, family.sub.noun, *after]
        return " ".join(words) + suffix

    def description(self, family: _Family) -> str:
        rng = self.rng
        sub = family.sub
        if sub.synonyms and rng.random() < 0.5:
            noun = rng.choice(sub.synonyms)
        else:
            noun = sub.noun.lower()
        template = rng.choice(INTRO_TEMPLATES)
        quality = rng.choice(QUALITY_WORDS)
        intro = template.format(
            brand=family.brand.name,
            model=family.model,
            quality=quality,
            a_quality=with_article(quality, noun),
            noun=noun,
            use=rng.choice(sub.uses),
        )
        pool = [
            fmt(spec.desc, family.attrs[spec.name])
            for spec in sub.attrs
            if spec.desc and not is_falsy(family.attrs[spec.name])
        ]
        pool.extend(sub.features)
        rng.shuffle(pool)
        body = pool[: rng.randint(1, 3)]
        if len(body) < 3 and rng.random() < 0.3:
            body.append(rng.choice(CLOSING_SENTENCES))
        sentence = intro[0].upper() + intro[1:]
        return " ".join([sentence, *body])

    @staticmethod
    def tags(family: _Family) -> list[str]:
        tags = [family.sub.key]
        for spec in family.sub.attrs:
            value = family.attrs[spec.name]
            if isinstance(value, bool) and value and spec.query:
                tags.append(spec.query)
        return tags

    # -- products ------------------------------------------------------------------------------
    def new_sku(self, brand: Brand, category: str) -> str:
        while True:
            number = self.rng.randint(10000, 99999)
            if number not in self.used_sku_numbers:
                self.used_sku_numbers.add(number)
                return f"{brand.code}-{CATEGORY_CODES[category]}-{number}"

    def emit(self, family: _Family) -> None:
        rng = self.rng
        description = self.description(family)
        tags = self.tags(family)
        variant: AttrSpec = family.sub.variant
        count = min(rng.choice(VARIANT_COUNTS), len(variant.values))
        for variant_value in rng.sample(list(variant.values), count):
            if self.full:
                return
            self.products.append(
                Product(
                    product_id=f"P{len(self.products) + 1:05d}",
                    sku=self.new_sku(family.brand, family.sub.category),
                    title=self.title(family, variant_value),
                    brand=family.brand.name,
                    category=family.sub.category,
                    subcategory=family.sub.key,
                    price=family.price,
                    currency="USD",
                    rating=round(min(5.0, max(1.0, rng.triangular(2.6, 5.0, 4.4))), 1),
                    review_count=min(20000, int(rng.paretovariate(1.1) * 8) - 8),
                    in_stock=rng.random() < IN_STOCK_PROBABILITY,
                    attributes={
                        "model": family.model,
                        **family.attrs,
                        variant.name: variant_value,
                    },
                    description=description,
                    tags=list(tags),
                )
            )

    def add_family(self) -> None:
        rng = self.rng
        sub = rng.choice(SUBCATEGORIES)
        brands = self.brands_for[sub.category]
        brand = rng.choice(brands)
        attrs = {spec.name: rng.choice(spec.values) for spec in sub.attrs}
        price = to_price(rng.uniform(*sub.price))
        family = _Family(sub, brand, self.new_model_code(sub.category), attrs, price)
        self.emit(family)

        if rng.random() < SIBLING_PROBABILITY:
            code = self.one_char_variant(family.model)
            if code is not None:
                sibling_attrs = dict(attrs)
                spec = rng.choice(sub.attrs)
                sibling_attrs[spec.name] = rng.choice(spec.values)
                sibling_price = to_price(price * rng.uniform(0.85, 1.15))
                self.emit(_Family(sub, brand, code, sibling_attrs, sibling_price))

        if rng.random() < CLONE_PROBABILITY:
            others = [b for b in brands if b != brand]
            if others:
                clone_price = to_price(price * rng.uniform(0.9, 1.1))
                clone_code = self.new_model_code(sub.category)
                self.emit(_Family(sub, rng.choice(others), clone_code, dict(attrs), clone_price))


def generate_catalog(size: int, seed: int) -> list[Product]:
    """Return exactly ``size`` products, deterministic for (size, seed)."""
    if size < 0:
        raise ValueError("size must be >= 0")
    builder = _CatalogBuilder(random.Random(seed), size)
    while not builder.full:
        builder.add_family()
    return builder.products
