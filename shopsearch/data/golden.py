"""Golden query set (SPEC §5): ~half generated from catalog data, ~half hand-written.

Hand-written queries live in YAML as query + *label rules* (see labels.py) plus a fixed dev/test
split; they are turned into product_id labels here, so labels stay consistent with whatever
catalog the seed produced. Generated queries are built from structured fields (model numbers,
attribute phrases, held-out synonyms, typos) and never copy a product title.

Splits: hand-written splits are stored in the YAML (assigned once by
:func:`assign_handwritten_splits`, stratified and seeded, then frozen). Generated queries are
split per type so that the *combined* set stays ~50/50 within each type.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shopsearch.data.generator import fmt, is_falsy
from shopsearch.data.labels import LabelRule, materialize, rule_matches
from shopsearch.data.vocab import (
    PRO_WORDS,
    QUERY_SYNONYMS,
    SUBCATEGORY_BY_KEY,
    AttrSpec,
    SubcategorySpec,
)
from shopsearch.errors import GoldenValidationError
from shopsearch.models import (
    ZERO_RESULT_TYPES,
    GoldenQuery,
    Product,
    QueryType,
    SearchFilters,
)

Split = Literal["dev", "test"]
Grade = Literal[1, 2]

GENERATED_COUNTS: dict[QueryType, int] = {
    QueryType.EXACT_SKU: 11,
    QueryType.PARTIAL_MODEL: 12,
    QueryType.BRAND_CATEGORY: 8,
    QueryType.ATTRIBUTE: 5,
    QueryType.FILTERED: 7,
    QueryType.TYPO: 8,
    QueryType.SYNONYM: 5,
}


def handwritten_split_seed(seed: int) -> str:
    return f"handwritten-split:{seed}"


class HandwrittenQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    type: QueryType
    split: Split
    filters: SearchFilters | None = None
    labels: list[LabelRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _labels_match_type(self) -> HandwrittenQuery:
        if self.type in ZERO_RESULT_TYPES and self.labels:
            raise ValueError(f"{self.type} queries must not have labels")
        if self.type not in ZERO_RESULT_TYPES and not self.labels:
            raise ValueError("needs at least one label rule")
        return self


@dataclass(frozen=True)
class Draft:
    """A golden query before labels are materialized against a catalog."""

    query_id: str
    query: str
    query_type: QueryType
    source: Literal["generated", "handwritten"]
    split: Split | None = None
    filters: SearchFilters | None = None
    rules: tuple[LabelRule, ...] = ()
    direct: tuple[tuple[str, Grade], ...] = ()


@dataclass(frozen=True)
class GoldenBuild:
    queries: list[GoldenQuery]
    skipped: list[str]  # query ids whose rules matched no product in this catalog


# ------------------------------------------------------------------ hand-written file
def parse_handwritten(path: Path) -> tuple[list[HandwrittenQuery], list[str]]:
    """Parse leniently: return the valid entries and a list of problems (never raises on content)."""
    if not path.is_file():
        return [], [f"hand-written golden file not found: {path}"]
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [], [f"invalid YAML: {exc}"]
    if not isinstance(raw, list):
        return [], ["expected a list of queries"]
    problems: list[str] = []
    queries: list[HandwrittenQuery] = []
    for index, item in enumerate(raw, start=1):
        label = item.get("id", f"entry {index}") if isinstance(item, dict) else f"entry {index}"
        try:
            queries.append(HandwrittenQuery.model_validate(item))
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"]) or "<entry>"
                problems.append(f"entry {index} ({label}): {loc}: {err['msg']}")
    counts = Counter(q.id for q in queries)
    problems.extend(f"duplicate id {i!r}" for i, n in counts.items() if n > 1)
    return queries, problems


def load_handwritten(path: Path) -> list[HandwrittenQuery]:
    queries, problems = parse_handwritten(path)
    if problems:
        raise GoldenValidationError(
            f"{path}: invalid hand-written queries ({len(problems)} problem(s)): {problems[0]}",
            hint="run `uv run shopsearch golden check` for the full report",
            details={"errors": problems},
        )
    return queries


def assign_handwritten_splits(
    queries: Sequence[tuple[str, QueryType]], seed: int
) -> dict[str, Split]:
    """Stratified ~50/50 split per type (dev gets the odd one), deterministic for the seed."""
    rng = random.Random(handwritten_split_seed(seed))
    by_type: dict[QueryType, list[str]] = defaultdict(list)
    for query_id, query_type in queries:
        by_type[query_type].append(query_id)
    split: dict[str, Split] = {}
    for query_type in QueryType:
        ids = list(by_type.get(query_type, []))
        rng.shuffle(ids)
        n_dev = math.ceil(len(ids) / 2)
        for i, query_id in enumerate(ids):
            split[query_id] = "dev" if i < n_dev else "test"
    return split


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


def model_style(model: str) -> str:
    if "-" in model:
        return "code"
    return "pro" if model.split()[0] in PRO_WORDS else "line"


def code_forms(model: str) -> tuple[str, str, str, str]:
    """MX-400 -> ("MX-400", "mx400", "mx 400", "mx-400")."""
    low = model.lower()
    return model, low.replace("-", ""), low.replace("-", " "), low


def _phrase_specs(sub: SubcategorySpec, product: Product) -> list[AttrSpec]:
    return [
        spec
        for spec in sub.attrs
        if spec.query and spec.name in product.attributes
        and not is_falsy(product.attributes[spec.name])
    ]  # fmt: skip


# ------------------------------------------------------------------ generated queries
class _Generator:
    def __init__(
        self, products: Sequence[Product], rng: random.Random, reserved: Iterable[str]
    ) -> None:
        self.products = list(products)
        self.rng = rng
        self.reserved = {text.casefold() for text in reserved}
        self.drafts: list[Draft] = []

    def _add(
        self,
        query_type: QueryType,
        query: str,
        *,
        filters: SearchFilters | None = None,
        rules: tuple[LabelRule, ...] = (),
        direct: tuple[tuple[str, Grade], ...] = (),
    ) -> None:
        n = sum(1 for d in self.drafts if d.query_type is query_type) + 1
        query_id = f"g-{query_type.value.replace('_', '-')}-{n:02d}"
        self.drafts.append(
            Draft(query_id, query, query_type, "generated", None, filters, rules, direct)
        )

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
                by_style[model_style(model)].append(model)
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
        code_seen = 0
        for model in (ordered + others)[:count]:
            sub = SUBCATEGORY_BY_KEY[models[model]]
            if model_style(model) == "code":
                # cycle MX-400 / mx400 / mx 400 / mx-400 so every spelling is covered
                form = code_forms(model)[code_seen % 4]
                code_seen += 1
            else:
                form = model.lower()
            noun = self.rng.choice([sub.noun.lower(), sub.key])
            rule = LabelRule(grade=2, where={"attributes.model": model, "subcategory": sub.key})
            self._add(QueryType.PARTIAL_MODEL, f"{form} {noun}", rules=(rule,))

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
        """Held-out synonyms only (QUERY_SYNONYMS never appear in that subcategory's text)."""
        keys = list(dict.fromkeys(p.subcategory for p in self.products))
        candidates = [
            (key, phrase)
            for key in keys
            for phrase in QUERY_SYNONYMS.get(key, ())
            if not any(phrase.casefold() in text for text in self.reserved)
        ]
        self.rng.shuffle(candidates)
        used_keys: set[str] = set()
        for key, phrase in candidates:
            if len(used_keys) == count:
                break
            if key in used_keys:
                continue
            used_keys.add(key)
            rule = LabelRule(grade=2, where={"subcategory": key})
            self._add(QueryType.SYNONYM, phrase, rules=(rule,))


def _split_generated(
    generated: Sequence[Draft], handwritten: Sequence[Draft], rng: random.Random
) -> list[Draft]:
    """Split generated queries so each type's combined dev/test counts differ by at most one."""
    hand_dev: Counter[QueryType] = Counter(d.query_type for d in handwritten if d.split == "dev")
    hand_all: Counter[QueryType] = Counter(d.query_type for d in handwritten)
    by_type: dict[QueryType, list[str]] = defaultdict(list)
    for draft in generated:
        by_type[draft.query_type].append(draft.query_id)
    split: dict[str, Split] = {}
    for query_type in QueryType:
        ids = by_type.get(query_type, [])
        rng.shuffle(ids)
        total = len(ids) + hand_all[query_type]
        n_dev = min(len(ids), max(0, math.ceil(total / 2) - hand_dev[query_type]))
        for i, query_id in enumerate(ids):
            split[query_id] = "dev" if i < n_dev else "test"
    return [replace(d, split=split[d.query_id]) for d in generated]


def golden_drafts(
    products: Sequence[Product], seed: int, handwritten: Sequence[HandwrittenQuery]
) -> list[Draft]:
    """All golden queries (generated + hand-written) with rules and splits, before labelling."""
    rng = random.Random(f"golden:{seed}")
    hand = [
        Draft(h.id, h.query, h.type, "handwritten", h.split, h.filters, tuple(h.labels))
        for h in handwritten
    ]
    gen = _Generator(products, rng, reserved=(h.query for h in handwritten))
    if products:
        gen.exact_sku(GENERATED_COUNTS[QueryType.EXACT_SKU])
        gen.partial_model(GENERATED_COUNTS[QueryType.PARTIAL_MODEL])
        gen.brand_category(
            GENERATED_COUNTS[QueryType.BRAND_CATEGORY], GENERATED_COUNTS[QueryType.TYPO]
        )
        gen.attribute(GENERATED_COUNTS[QueryType.ATTRIBUTE])
        gen.filtered(GENERATED_COUNTS[QueryType.FILTERED])
        gen.synonym(GENERATED_COUNTS[QueryType.SYNONYM])
    return _split_generated(gen.drafts, hand, rng) + hand


def draft_labels(products: Sequence[Product], draft: Draft) -> dict[str, Grade]:
    return dict(draft.direct) or materialize(products, draft.rules, draft.filters)


def generate_golden(
    products: Sequence[Product], seed: int, handwritten: Sequence[HandwrittenQuery]
) -> GoldenBuild:
    queries: list[GoldenQuery] = []
    skipped: list[str] = []
    for draft in golden_drafts(products, seed, handwritten):
        labels = draft_labels(products, draft)
        if draft.query_type not in ZERO_RESULT_TYPES and not labels:
            skipped.append(draft.query_id)
            continue
        if draft.split is None:  # pragma: no cover - every draft gets a split above
            raise RuntimeError(f"no split for {draft.query_id}")
        queries.append(
            GoldenQuery(
                query_id=draft.query_id,
                query=draft.query,
                query_type=draft.query_type,
                filters=draft.filters,
                relevant=labels,
                split=draft.split,
            )
        )
    return GoldenBuild(queries, skipped)


def split_counts(queries: Iterable[GoldenQuery]) -> dict[str, dict[str, int]]:
    """query_type -> {"dev": n, "test": n}, in QueryType order (types with no queries omitted)."""
    counts: Mapping[tuple[QueryType, str], int] = Counter((q.query_type, q.split) for q in queries)
    out: dict[str, dict[str, int]] = {}
    for query_type in QueryType:
        dev, test = counts.get((query_type, "dev"), 0), counts.get((query_type, "test"), 0)
        if dev or test:
            out[query_type.value] = {"dev": dev, "test": test}
    return out
