"""`shopsearch golden check`: validate the golden set against the actual catalog.

Levels:
* error   - the golden set is wrong or unusable; the command exits non-zero
* warning - worth a look (e.g. a rule that matches nothing, a type with < 4 test queries)
* info    - informational (e.g. a grade-2 set larger than 25 products)

Checks per query: products matched by each label rule (after request filters), grade-2/grade-1
counts, unknown attribute keys/values (scoped to the rule's subcategory when it names one;
numbers compare numerically, strings exactly, bools only with bools), unknown brand/category/
subcategory values, unanswerable queries (no grade-2 product), overly broad queries, and for
synonym queries the catalog document counts of each key term after the BM25 tokenizer.
Set-level: schema problems, duplicate ids, missing/invalid split, counts per type per split.
"""

from __future__ import annotations

import difflib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from shopsearch.data.golden import Draft, draft_labels, split_counts
from shopsearch.data.labels import RuleValue, rule_matches
from shopsearch.data.vocab import QUERY_SYNONYMS, SUBCATEGORIES, SUBCATEGORY_BY_KEY
from shopsearch.models import (
    ZERO_RESULT_TYPES,
    AttributeValue,
    GoldenQuery,
    Product,
    QueryType,
    SearchFilters,
)
from shopsearch.retrieval.filters import product_matches
from shopsearch.text.tokenizer import product_tokens, tokenize

Level = Literal["error", "warning", "info"]
BROAD_THRESHOLD = 25
MIN_TEST_QUERIES = 4
_STRING_FIELDS = ("brand", "category", "subcategory")

# British -> American forms checked for spelling_variant queries. The catalog uses American
# spelling; a valid spelling_variant query uses a British form that occurs in ZERO catalog
# documents, and the American form must occur on every grade-2 target product.
BRITISH_TO_AMERICAN: dict[str, str] = {
    "grey": "gray",
    "aluminium": "aluminum",
    "moisturiser": "moisturizer",
    "moisturisers": "moisturizers",
    "colour": "color",
    "sulphate": "sulfate",
    "microfibre": "microfiber",
    "fibre": "fiber",
    "favourite": "favorite",
    "centre": "center",
    "cosy": "cozy",
    "litre": "liter",
}


@dataclass(frozen=True)
class Issue:
    level: Level
    query_id: str | None
    message: str


@dataclass(frozen=True)
class RuleReport:
    grade: int
    where: dict[str, RuleValue]
    matches: int  # products matching this rule AND the request filters


@dataclass(frozen=True)
class TermCount:
    term: str
    catalog_docs: int  # products anywhere in the catalog whose text contains the term
    target_docs: int  # ... among this query's labelled (target) products
    targets: int


@dataclass(frozen=True)
class VariantCount:
    british: str
    american: str
    british_docs: int  # catalog documents containing the British form (must be 0)
    american_docs: int  # catalog documents containing the American form
    american_targets: int  # grade-2 targets containing the American form (must be all)
    targets: int


@dataclass(frozen=True)
class QueryReport:
    query_id: str
    query: str
    query_type: QueryType
    source: str
    split: str | None
    filters: SearchFilters | None
    rules: list[RuleReport]
    grade2: int
    grade1: int
    terms: list[TermCount] = field(default_factory=list)
    variants: list[VariantCount] = field(default_factory=list)
    matched_subcategories: list[str] = field(default_factory=list)  # zero-result types only


@dataclass(frozen=True)
class GoldenCheckReport:
    catalog_size: int
    queries: list[QueryReport]
    issues: list[Issue]
    counts: dict[str, dict[str, int]]  # query_type -> {"dev": n, "test": n}

    def count(self, level: Level) -> int:
        return sum(1 for issue in self.issues if issue.level == level)

    @property
    def has_errors(self) -> bool:
        return self.count("error") > 0

    def issues_for(self, query_id: str) -> list[Issue]:
        return [i for i in self.issues if i.query_id == query_id]


# ------------------------------------------------------------------ typed value comparison
def _typed(value: AttributeValue) -> tuple[str, object]:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int | float):
        return ("number", float(value))
    return ("str", value)


def _describe(value: AttributeValue) -> str:
    return f"{value!r} ({type(value).__name__})"


class _CatalogIndex:
    def __init__(self, products: Sequence[Product]) -> None:
        self.fields: dict[str, set[str]] = {f: set() for f in _STRING_FIELDS}
        self.attrs: dict[str, dict[str, set[tuple[str, object]]]] = {}
        self.attr_examples: dict[str, dict[str, list[AttributeValue]]] = {}
        for p in products:
            self.fields["brand"].add(p.brand)
            self.fields["category"].add(p.category)
            self.fields["subcategory"].add(p.subcategory)
            sub_attrs = self.attrs.setdefault(p.subcategory, {})
            sub_examples = self.attr_examples.setdefault(p.subcategory, {})
            for name, value in p.attributes.items():
                if _typed(value) not in sub_attrs.setdefault(name, set()):
                    sub_attrs[name].add(_typed(value))
                    sub_examples.setdefault(name, []).append(value)

    def scope(self, where: Mapping[str, RuleValue]) -> list[str]:
        sub = where.get("subcategory")
        if sub is None:
            return sorted(self.attrs)
        subs = sub if isinstance(sub, list) else [sub]
        return [s for s in (str(x) for x in subs) if s in self.attrs]

    def values(self, subs: Iterable[str], name: str) -> tuple[set[tuple[str, object]], list[str]]:
        typed: set[tuple[str, object]] = set()
        examples: list[AttributeValue] = []
        for sub in subs:
            typed |= self.attrs.get(sub, {}).get(name, set())
            examples.extend(self.attr_examples.get(sub, {}).get(name, []))
        shown = sorted({_describe(v) for v in examples})
        return typed, shown


def _rule_issues(index: _CatalogIndex, where: Mapping[str, RuleValue], query_id: str) -> list[Issue]:
    issues: list[Issue] = []
    for key, expected in where.items():
        field_name, _, op = key.partition("__")
        options = expected if isinstance(expected, list) else [expected]
        if field_name in _STRING_FIELDS:
            for value in options:
                if value not in index.fields[field_name]:
                    close = difflib.get_close_matches(str(value), sorted(index.fields[field_name]))
                    issues.append(
                        Issue("error", query_id, f"{field_name} {_describe(value)} not in catalog"
                              + (f"; did you mean {close}?" if close else ""))
                    )  # fmt: skip
            continue
        if field_name == "in_stock":
            if not all(isinstance(v, bool) for v in options):
                issues.append(Issue("error", query_id, "in_stock must be true/false"))
            continue
        if field_name in ("price", "rating"):
            continue  # type enforced by LabelRule for comparisons
        name = field_name.removeprefix("attributes.")
        subs = index.scope(where)
        typed, shown = index.values(subs, name)
        scope = ", ".join(subs) if "subcategory" in where else "any subcategory"
        if not typed:
            used = sorted({a for s in subs for a in index.attrs.get(s, {})})
            issues.append(
                Issue("error", query_id, f"attribute {name!r} is not used by {scope}; it uses {used}")
            )
            continue
        if op:  # numeric comparison: the attribute must be numeric
            if not any(kind == "number" for kind, _ in typed):
                issues.append(
                    Issue("error", query_id, f"{key}: attribute {name!r} is not numeric in {scope}")
                )
            continue
        for value in options:
            if _typed(value) not in typed:
                issues.append(
                    Issue(
                        "error",
                        query_id,
                        f"attributes.{name} = {_describe(value)} does not occur in {scope}; "
                        f"catalog values: {shown}",
                    )
                )
    return issues


def _filter_issues(index: _CatalogIndex, filters: SearchFilters | None, query_id: str) -> list[Issue]:
    issues: list[Issue] = []
    if filters is None:
        return issues
    for name in ("brand", "category"):
        value = getattr(filters, name)
        if value is not None and value not in index.fields[name]:
            issues.append(Issue("error", query_id, f"filter {name}={value!r} not in catalog"))
    return issues


def _key_terms(draft: Draft, target_subcategories: Iterable[str]) -> list[str]:
    """Query tokens that are neither the canonical subcategory name nor a rule key/value."""
    excluded: set[str] = set()
    for key in target_subcategories:
        sub = SUBCATEGORY_BY_KEY.get(key)
        excluded |= set(tokenize(key))
        if sub is not None:
            excluded |= set(tokenize(sub.noun))
    for rule in draft.rules:
        for rule_key, value in rule.where.items():
            name = rule_key.partition("__")[0].removeprefix("attributes.")
            excluded |= set(tokenize(name.replace("_", " ")))
            for option in value if isinstance(value, list) else [value]:
                if not isinstance(option, bool):
                    excluded |= set(tokenize(str(option)))
    return [t for t in dict.fromkeys(tokenize(draft.query)) if t not in excluded]


def subcategory_matches(query: str) -> list[str]:
    """Subcategories whose name, noun or any synonym is fully contained in the query.

    Uses light stemming on both sides so "sofas" / "sofa" and "bookcases" / "bookcase" match.
    """
    query_tokens = set(tokenize(query, stemming=True))
    matches: list[str] = []
    for sub in SUBCATEGORIES:
        phrases = (sub.key, sub.noun, *sub.synonyms, *QUERY_SYNONYMS.get(sub.key, ()))
        for phrase in phrases:
            phrase_tokens = set(tokenize(phrase, stemming=True))
            if phrase_tokens and phrase_tokens <= query_tokens:
                matches.append(sub.key)
                break
    return matches


def check_golden(
    products: Sequence[Product],
    drafts: Sequence[Draft],
    schema_problems: Sequence[str] = (),
    *,
    stemming: bool = False,
) -> GoldenCheckReport:
    index = _CatalogIndex(products)
    issues: list[Issue] = [Issue("error", None, problem) for problem in schema_problems]
    by_id = {p.product_id: p for p in products}
    tokens_by_id: dict[str, set[str]] = {}

    def doc_tokens(product: Product) -> set[str]:
        if product.product_id not in tokens_by_id:
            tokens_by_id[product.product_id] = product_tokens(product, stemming=stemming)
        return tokens_by_id[product.product_id]

    ids = Counter(d.query_id for d in drafts)
    issues.extend(Issue("error", i, f"duplicate query id {i!r}") for i, n in ids.items() if n > 1)

    reports: list[QueryReport] = []
    final: list[GoldenQuery] = []
    for draft in drafts:
        qid = draft.query_id
        if draft.split not in ("dev", "test"):
            issues.append(Issue("error", qid, f"missing or invalid split {draft.split!r}"))
        issues.extend(_filter_issues(index, draft.filters, qid))
        rule_reports = []
        for rule in draft.rules:
            issues.extend(_rule_issues(index, rule.where, qid))
            matches = sum(
                1
                for p in products
                if rule_matches(p, rule.where)
                and (draft.filters is None or product_matches(p, draft.filters))
            )
            rule_reports.append(RuleReport(rule.grade, dict(rule.where), matches))
            if matches == 0:
                issues.append(
                    Issue("warning", qid, f"grade-{rule.grade} rule {dict(rule.where)} matches 0 products")
                )
        labels = draft_labels(products, draft)
        grade2 = sum(1 for g in labels.values() if g == 2)
        grade1 = len(labels) - grade2

        if draft.query_type in ZERO_RESULT_TYPES:
            if labels:
                issues.append(Issue("error", qid, f"{draft.query_type} query has labels"))
        elif grade2 == 0:
            issues.append(Issue("error", qid, f"unanswerable: 0 grade-2 products ({grade1} grade-1)"))
        elif grade2 > BROAD_THRESHOLD:
            issues.append(Issue("info", qid, f"broad: {grade2} grade-2 products (> {BROAD_THRESHOLD})"))

        terms: list[TermCount] = []
        if draft.query_type is QueryType.SYNONYM:
            targets = [by_id[pid] for pid in labels]
            for term in _key_terms(draft, {p.subcategory for p in targets}):
                in_catalog = sum(1 for p in products if term in doc_tokens(p))
                in_targets = sum(1 for p in targets if term in doc_tokens(p))
                terms.append(TermCount(term, in_catalog, in_targets, len(targets)))
                if in_targets:
                    issues.append(
                        Issue(
                            "error",
                            qid,
                            f"synonym term {term!r} appears in {in_targets} of {len(targets)} "
                            "target products' text (BM25 can match it lexically)",
                        )
                    )
            if not terms:
                issues.append(Issue("warning", qid, "synonym query has no key terms to check"))

        variants: list[VariantCount] = []
        if draft.query_type is QueryType.SPELLING_VARIANT:
            targets = [by_id[pid] for pid, grade in labels.items() if grade == 2]
            for british in dict.fromkeys(tokenize(draft.query)):
                american = BRITISH_TO_AMERICAN.get(british)
                if american is None:
                    continue
                count = VariantCount(
                    british,
                    american,
                    british_docs=sum(1 for p in products if british in doc_tokens(p)),
                    american_docs=sum(1 for p in products if american in doc_tokens(p)),
                    american_targets=sum(1 for p in targets if american in doc_tokens(p)),
                    targets=len(targets),
                )
                variants.append(count)
                if count.british_docs:
                    issues.append(
                        Issue("error", qid, f"British form {british!r} occurs in "
                              f"{count.british_docs} catalog documents (must be 0)")
                    )  # fmt: skip
                if count.american_targets < count.targets:
                    issues.append(
                        Issue("error", qid, f"American form {american!r} is on only "
                              f"{count.american_targets} of {count.targets} grade-2 targets")
                    )  # fmt: skip
            if not variants:
                issues.append(
                    Issue("error", qid, "no known British spelling in query "
                          "(add the pair to BRITISH_TO_AMERICAN)")
                )  # fmt: skip

        matched: list[str] = []
        if draft.query_type in ZERO_RESULT_TYPES:
            matched = subcategory_matches(draft.query)
            if matched:
                issues.append(
                    Issue("error", qid, f"zero-result query matches catalog subcategory {matched}")
                )
            for term in dict.fromkeys(tokenize(draft.query)):
                docs = sum(1 for p in products if term in doc_tokens(p))
                terms.append(TermCount(term, docs, 0, 0))
            # zero_result vs zero_result_hard is a human judgment of *semantic* nearness
            # (e.g. "wedding dress" is near apparel). Lexical overlap is a different axis:
            # it predicts whether BM25 returns anything. Reported, never enforced.
            overlapping = [t.term for t in terms if t.catalog_docs]
            if overlapping:
                issues.append(
                    Issue("info", qid, f"lexical overlap with catalog text: {overlapping} "
                          "(BM25 will return hits)")
                )  # fmt: skip

        reports.append(
            QueryReport(qid, draft.query, draft.query_type, draft.source, draft.split,
                        draft.filters, rule_reports, grade2, grade1, terms, variants, matched)
        )  # fmt: skip
        if draft.split in ("dev", "test") and (labels or draft.query_type in ZERO_RESULT_TYPES):
            final.append(
                GoldenQuery(query_id=qid, query=draft.query, query_type=draft.query_type,
                            filters=draft.filters, relevant=labels, split=draft.split)
            )  # fmt: skip

    counts = split_counts(final)
    for query_type, per_split in counts.items():
        if per_split["test"] < MIN_TEST_QUERIES:
            issues.append(
                Issue("warning", None,
                      f"type {query_type} has only {per_split['test']} test queries (< {MIN_TEST_QUERIES})")
            )  # fmt: skip
    return GoldenCheckReport(len(products), reports, issues, counts)
