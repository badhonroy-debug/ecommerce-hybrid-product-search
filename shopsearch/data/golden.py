"""Golden query set (SPEC §5): ~half generated from catalog data, ~half hand-written.

Hand-written queries live in YAML as query + *label rules* (see labels.py) and are turned into
product_id labels here, so labels stay consistent with whatever catalog the seed produced.
Generated queries are built from structured fields (model numbers, attribute phrases, synonyms,
typos) and never copy a product title.

The dev/test split is stratified by query_type and seeded.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shopsearch.data.generator import fmt, is_falsy
from shopsearch.data.labels import LabelRule, materialize, rule_matches
from shopsearch.data.vocab import PRO_WORDS, SUBCATEGORY_BY_KEY, AttrSpec, SubcategorySpec
from shopsearch.errors import GoldenValidationError
from shopsearch.models import GoldenQuery, Product, QueryType, SearchFilters

GENERATED_COUNTS: dict[QueryType, int] = {
    QueryType.EXACT_SKU: 11,
    QueryType.PARTIAL_MODEL: 11,
    QueryType.BRAND_CATEGORY: 8,
    QueryType.ATTRIBUTE: 5,
    QueryType.FILTERED: 7,
    QueryType.TYPO: 8,
    QueryType.SYNONYM: 5,
}


class HandwrittenQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    type: QueryType
    filters: SearchFilters | None = None
    labels: list[LabelRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _labels_match_type(self) -> HandwrittenQuery:
        if self.type is QueryType.ZERO_RESULT and self.labels:
            raise ValueError("zero_result queries must not have labels")
        if self.type is not QueryType.ZERO_RESULT and not self.labels:
            raise ValueError("needs at least one label rule")
        return self


@dataclass(frozen=True)
class _Draft:
    query_id: str
    query: str
    query_type: QueryType
    filters: SearchFilters | None = None
    rules: tuple[LabelRule, ...] = ()
    direct: tuple[tuple[str, Literal[1, 2]], ...] = ()


@dataclass(frozen=True)
class GoldenBuild:
    queries: list[GoldenQuery]
    skipped: list[str]  # query ids whose rules matched no product in this catalog


# ------------------------------------------------------------------ hand-written file
def load_handwritten(path: Path) -> list[HandwrittenQuery]:
    if not path.is_file():
        raise GoldenValidationError(f"Hand-written golden file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise GoldenValidationError(f"{path}: invalid YAML: {exc}") from None
    if not isinstance(raw, list):
        raise GoldenValidationError(f"{path}: expected a list of queries")
    problems: list[str] = []
    queries: list[HandwrittenQuery] = []
    for index, item in enumerate(raw, start=1):
        try:
            queries.append(HandwrittenQuery.model_validate(item))
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"])
                problems.append(f"entry {index}: {loc}: {err['msg']}")
    ids = [q.id for q in queries]
    problems.extend(f"duplicate id {i!r}" for i in sorted({i for i in ids if ids.count(i) > 1}))
    if problems:
        raise GoldenValidationError(f"{path}: invalid hand-written queries", details={"errors": problems})
    return queries


# ------------------------------------------------------------------ text helpers
def make_typo(word: str, rng: random.Random) -> str:
    """One deletion or adjacent swap, never touching the first letter."""
    if len(word) < 4:
        return word
    for _ in range(20):
        if rng.random() < 0.5:
            i = rng.randint(1, len(word) - 1)
            candidate = word[:i] + word[i + 1 :]
        else:
            i = rng.randint(1, len(word) - 2)
            candidate = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        if candidate != word:
            return candidate
    return word[:-1]


def _typo_phrase(phrase: str, rng: random.Random) -> str:
    words = phrase.split()
    longest = max(range(len(words)), key=lambda i: len(words[i]))
    words[longest] = make_typo(words[longest], rng)
    return " ".join(words)


def _with_noun(phrase: str, noun: str) -> str:
    return f"{noun} {phrase}" if phrase.startswith(("for ", "with ")) else f"{phrase} {noun}"


def _model_style(model: str) -> str:
    if "-" in model:
        return "code"
    return "pro" if model.split()[0] in PRO_WORDS else "line"


def _phrase_specs(sub: SubcategorySpec, product: Product) -> list[AttrSpec]:
    return [
        spec
        for spec in sub.attrs
        if spec.query and spec.name in product.attributes
        and not is_falsy(product.attributes[spec.name])
    ]  # fmt: skip


# ------------------------------------------------------------------ generated queries
class _Generator:
    def __init__(self, products: Sequence[Product], rng: random.Random) -> None:
        self.products = list(products)
        self.rng = rng
        self.drafts: list[_Draft] = []

    def _add(
        self,
        query_type: QueryType,
        query: str,
        *,
        filters: SearchFilters | None = None,
        rules: tuple[LabelRule, ...] = (),
        direct: tuple[tuple[str, Literal[1, 2]], ...] = (),
    ) -> None:
        n = sum(1 for d in self.drafts if d.query_type is query_type) + 1
        query_id = f"g-{query_type.value.replace('_', '-')}-{n:02d}"
        self.drafts.append(_Draft(query_id, query, query_type, filters, rules, direct))

    def exact_sku(self, count: int) -> None:
        for product in self.rng.sample(self.products, min(count, len(self.products))):
            self._add(QueryType.EXACT_SKU, product.sku, direct=((product.product_id, 2),))

    def partial_model(self, count: int) -> None:
        models: dict[str, str] = {}
        for p in self.products:
            models.setdefault(str(p.attributes["model"]), p.subcategory)
        buckets: dict[str, list[str]] = defaultdict(list)
        for model in models:
            for i in range(len(model)):
                buckets[model[:i] + "\0" + model[i + 1 :]].append(model)
        with_sibling = {m for group in buckets.values() if len(group) > 1 for m in group}
        # Rotate across model-number styles (MX-400 / Pro 3S / Summit 12) so line-style names,
        # which collide most often by chance, don't crowd out SKU-like codes.
        by_style: dict[str, list[str]] = {"code": [], "pro": [], "line": []}
        for model in models:
            if model in with_sibling:
                by_style[_model_style(model)].append(model)
        for group in by_style.values():
            self.rng.shuffle(group)
        ordered = [
            group[i]
            for i in range(max(map(len, by_style.values()), default=0))
            for group in by_style.values()
            if i < len(group)
        ]
        others = [m for m in models if m not in with_sibling]
        self.rng.shuffle(others)
        for model in (ordered + others)[:count]:
            sub = SUBCATEGORY_BY_KEY[models[model]]
            low = model.lower()
            forms = [low, low.replace("-", ""), low.replace("-", " ")] if "-" in low else [low]
            noun = self.rng.choice([sub.noun.lower(), sub.key])
            rule = LabelRule(grade=2, where={"attributes.model": model, "subcategory": sub.key})
            self._add(QueryType.PARTIAL_MODEL, f"{self.rng.choice(forms)} {noun}", rules=(rule,))

    def _brand_pairs(self) -> list[tuple[str, str]]:
        counts: dict[tuple[str, str], int] = {}
        for p in self.products:
            counts[(p.brand, p.subcategory)] = counts.get((p.brand, p.subcategory), 0) + 1
        pairs = [pair for pair, n in counts.items() if n >= 2] or list(counts)
        self.rng.shuffle(pairs)
        return pairs

    def brand_category(self, count: int, typo_count: int) -> None:
        pairs = self._brand_pairs()
        for brand, key in pairs[:count]:
            text = f"{brand} {key}" if self.rng.random() < 0.5 else f"{brand.lower()} {key}"
            rule = LabelRule(grade=2, where={"brand": brand, "subcategory": key})
            self._add(QueryType.BRAND_CATEGORY, text, rules=(rule,))
        typo_pairs = pairs[count : count + typo_count] or pairs[:typo_count]
        for brand, key in typo_pairs:
            text = f"{make_typo(brand.lower(), self.rng)} {_typo_phrase(key, self.rng)}"
            rule = LabelRule(grade=2, where={"brand": brand, "subcategory": key})
            self._add(QueryType.TYPO, text, rules=(rule,))

    def _distinct_sub_products(self) -> list[Product]:
        seen: set[str] = set()
        picked: list[Product] = []
        for p in self.rng.sample(self.products, len(self.products)):
            if p.subcategory not in seen and _phrase_specs(SUBCATEGORY_BY_KEY[p.subcategory], p):
                seen.add(p.subcategory)
                picked.append(p)
        return picked

    def attribute(self, count: int) -> None:
        for p in self._distinct_sub_products()[:count]:
            sub = SUBCATEGORY_BY_KEY[p.subcategory]
            spec = self.rng.choice(_phrase_specs(sub, p))
            value = p.attributes[spec.name]
            variant = sub.variant
            variant_value = p.attributes[variant.name]
            base = _with_noun(fmt(spec.query or "{v}", value), sub.noun.lower())
            variant_phrase = fmt(variant.query or "{v}", variant_value)
            text = (
                f"{variant_phrase} {base}" if variant.name == "color" else f"{base} {variant_phrase}"
            )
            attr_key = f"attributes.{spec.name}"
            rules = (
                LabelRule(
                    grade=2,
                    where={
                        "subcategory": sub.key,
                        attr_key: value,
                        f"attributes.{variant.name}": variant_value,
                    },
                ),
                LabelRule(grade=1, where={"subcategory": sub.key, attr_key: value}),
            )
            self._add(QueryType.ATTRIBUTE, text, rules=rules)

    def filtered(self, count: int) -> None:
        for p in self._distinct_sub_products()[:count]:
            sub = SUBCATEGORY_BY_KEY[p.subcategory]
            spec = self.rng.choice(_phrase_specs(sub, p))
            value = p.attributes[spec.name]
            where = {"subcategory": sub.key, f"attributes.{spec.name}": value}
            prices = sorted(q.price for q in self.products if rule_matches(q, where))
            median = prices[len(prices) // 2]
            kind = self.rng.choice(("max_price", "max_price_in_stock", "min_rating"))
            if kind == "min_rating":
                filters = SearchFilters(min_rating=4.0)
            else:
                filters = SearchFilters(
                    max_price=float(math.ceil(median / 10) * 10),
                    in_stock=True if kind == "max_price_in_stock" else None,
                )
            text = _with_noun(fmt(spec.query or "{v}", value), sub.noun.lower())
            rule = LabelRule(grade=2, where=where)
            self._add(QueryType.FILTERED, text, filters=filters, rules=(rule,))

    def synonym(self, count: int) -> None:
        keys = list(dict.fromkeys(p.subcategory for p in self.products))
        keys = [k for k in keys if SUBCATEGORY_BY_KEY[k].synonyms]
        for key in self.rng.sample(keys, min(count, len(keys))):
            text = self.rng.choice(SUBCATEGORY_BY_KEY[key].synonyms)
            self._add(QueryType.SYNONYM, text, rules=(LabelRule(grade=2, where={"subcategory": key}),))


def _split(drafts: Sequence[_Draft], rng: random.Random) -> dict[str, Literal["dev", "test"]]:
    by_type: dict[QueryType, list[str]] = defaultdict(list)
    for draft in drafts:
        by_type[draft.query_type].append(draft.query_id)
    split: dict[str, Literal["dev", "test"]] = {}
    for query_type in QueryType:
        ids = by_type.get(query_type, [])
        rng.shuffle(ids)
        n_dev = math.ceil(len(ids) / 2)
        for i, query_id in enumerate(ids):
            split[query_id] = "dev" if i < n_dev else "test"
    return split


def generate_golden(
    products: Sequence[Product], seed: int, handwritten: Sequence[HandwrittenQuery]
) -> GoldenBuild:
    rng = random.Random(f"golden:{seed}")
    gen = _Generator(products, rng)
    if products:
        gen.exact_sku(GENERATED_COUNTS[QueryType.EXACT_SKU])
        gen.partial_model(GENERATED_COUNTS[QueryType.PARTIAL_MODEL])
        gen.brand_category(
            GENERATED_COUNTS[QueryType.BRAND_CATEGORY], GENERATED_COUNTS[QueryType.TYPO]
        )
        gen.attribute(GENERATED_COUNTS[QueryType.ATTRIBUTE])
        gen.filtered(GENERATED_COUNTS[QueryType.FILTERED])
        gen.synonym(GENERATED_COUNTS[QueryType.SYNONYM])
    drafts = gen.drafts + [
        _Draft(h.id, h.query, h.type, h.filters, tuple(h.labels)) for h in handwritten
    ]

    kept: list[tuple[_Draft, dict[str, Literal[1, 2]]]] = []
    skipped: list[str] = []
    for draft in drafts:
        labels = dict(draft.direct) or materialize(products, draft.rules, draft.filters)
        if draft.query_type is not QueryType.ZERO_RESULT and not labels:
            skipped.append(draft.query_id)
            continue
        kept.append((draft, labels))

    split = _split([d for d, _ in kept], rng)
    queries = [
        GoldenQuery(
            query_id=d.query_id,
            query=d.query,
            query_type=d.query_type,
            filters=d.filters,
            relevant=labels,
            split=split[d.query_id],
        )
        for d, labels in kept
    ]
    return GoldenBuild(queries, skipped)
