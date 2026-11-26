"""Probe set: extra queries for behaviours the frozen golden set barely covers (D-028).

``data/probe_queries.yaml`` is separate from golden-v1 (which stays frozen) and is never used
for tuning: thresholds come from the golden dev split and the query-filter parser has no
parameters, so the probe numbers are held-out checks.

Kinds:
* ``zero_result``: the catalog sells nothing that fits ("hard" ones share words with it).
  Measures abstention: how often the best rerank score falls below the threshold.
* ``negation``: the shopper says what they do NOT want ("not wireless", "instead of roads").
* ``price``: a price/stock constraint written in the query text ("under $50"). ``constraint``
  states the expected filter, independently of the parser.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shopsearch.data.golden_check import subcategory_matches
from shopsearch.data.labels import LabelRule, materialize
from shopsearch.models import Product, SearchFilters

ProbeKind = Literal["zero_result", "negation", "price"]


class PriceConstraint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    in_stock: bool | None = None

    def satisfied_by(self, product: Product) -> bool:
        if self.min_price is not None and product.price < self.min_price:
            return False
        if self.max_price is not None and product.price > self.max_price:
            return False
        return not (self.in_stock and not product.in_stock)


class ProbeQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    kind: ProbeKind
    hard: bool = False  # zero_result only: shares words with the catalog
    constraint: PriceConstraint | None = None  # price only
    labels: list[LabelRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _shape(self) -> ProbeQuery:
        if self.kind == "zero_result" and self.labels:
            raise ValueError("zero_result probes have no labels")
        if self.kind != "zero_result" and not self.labels:
            raise ValueError(f"{self.kind} probes need labels")
        if (self.kind == "price") != (self.constraint is not None):
            raise ValueError("a constraint is required for price probes, and only for them")
        if self.hard and self.kind != "zero_result":
            raise ValueError("'hard' applies to zero_result probes only")
        return self


@dataclass
class ProbeCheck:
    probes: list[ProbeQuery]
    errors: list[str] = field(default_factory=list)
    label_counts: dict[str, dict[int, int]] = field(default_factory=dict)  # id -> grade -> n

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_probes(path: Path) -> tuple[list[ProbeQuery], list[str]]:
    if not path.is_file():
        return [], [f"probe file not found: {path}"]
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [], [f"invalid YAML: {exc}"]
    if not isinstance(raw, list):
        return [], ["expected a list of probes"]
    probes: list[ProbeQuery] = []
    errors: list[str] = []
    for index, item in enumerate(raw, start=1):
        try:
            probes.append(ProbeQuery.model_validate(item))
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"]) or "<entry>"
                errors.append(f"entry {index}: {loc}: {err['msg']}")
    duplicates = [i for i, n in Counter(p.id for p in probes).items() if n > 1]
    errors.extend(f"duplicate id {i!r}" for i in duplicates)
    return probes, errors


def probe_labels(products: Sequence[Product], probe: ProbeQuery) -> dict[str, Literal[1, 2]]:
    return materialize(products, probe.labels, None)


def check_probes(
    products: Sequence[Product], path: Path, golden_queries: Sequence[str] = ()
) -> ProbeCheck:
    """Schema, labels match products, zero-result probes name no catalog subcategory."""
    probes, errors = parse_probes(path)
    report = ProbeCheck(probes, errors)
    golden = {q.strip().lower() for q in golden_queries}
    for probe in probes:
        if probe.query.strip().lower() in golden:
            report.errors.append(f"{probe.id}: duplicates a golden query")
        if probe.kind == "zero_result":
            matched = subcategory_matches(probe.query)
            if matched:
                report.errors.append(f"{probe.id}: zero_result probe matches {matched}")
            continue
        labels = probe_labels(products, probe)
        counts = Counter(labels.values())
        report.label_counts[probe.id] = {2: counts.get(2, 0), 1: counts.get(1, 0)}
        if not counts.get(2):
            report.errors.append(f"{probe.id}: no product gets grade 2")
        if probe.constraint is not None:
            by_id = {p.product_id: p for p in products}
            broken = [pid for pid in labels if not probe.constraint.satisfied_by(by_id[pid])]
            if broken:
                report.errors.append(
                    f"{probe.id}: {len(broken)} labelled product(s) violate the constraint"
                )
    return report


def load_probes(products: Sequence[Product], path: Path) -> list[ProbeQuery]:
    from shopsearch.errors import GoldenValidationError

    report = check_probes(products, path)
    if not report.ok:
        raise GoldenValidationError(
            f"{path}: invalid probe set: {report.errors[0]}",
            hint="run `uv run shopsearch golden probes` for the full report",
            details={"errors": report.errors},
        )
    return report.probes


def constraint_filters(probe: ProbeQuery) -> SearchFilters:
    """The probe's constraint as request filters (used only for reporting)."""
    c = probe.constraint
    if c is None:
        return SearchFilters()
    return SearchFilters(min_price=c.min_price, max_price=c.max_price, in_stock=c.in_stock)
