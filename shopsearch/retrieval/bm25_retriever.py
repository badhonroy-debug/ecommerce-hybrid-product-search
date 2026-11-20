"""BM25 lexical retriever over rank_bm25.BM25Okapi (SPEC §6, §8; docs/DECISIONS.md D-001, D-018).

* rank_bm25 has no field weights, so each document's token list is
  title tokens x TITLE_BOOST + brand tokens x BRAND_BOOST + category/subcategory, attribute
  values, tags and description tokens.
* Candidates are documents sharing at least one token with the processed query (D-001), never
  "score > 0": BM25Okapi floors negative IDF to epsilon * average_idf, gives IDF 0 to a term in
  exactly half the docs and negative scores to every doc in a 1-document corpus.
* Filters are applied before ranking, so a filtered-out product never takes a top-k slot.
* The tokenized corpus is persisted as JSON (never pickle) and BM25Okapi is rebuilt on load.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from shopsearch.errors import IndexMismatchError, IndexMissingError
from shopsearch.interfaces import Candidate
from shopsearch.models import Product, SearchFilters
from shopsearch.retrieval.filters import product_matches
from shopsearch.text.tokenizer import product_text_fields, tokenize, unique

CORPUS_FILE = "bm25_corpus.json"
CORPUS_FORMAT_VERSION = 1
# Bump whenever document_tokens() or the tokenizer changes what gets indexed; the manifest
# compares it so `index` rebuilds instead of reusing a corpus built by older code.
DOCUMENT_VERSION = 2  # 2: SKU field indexed (whole + parts)


@dataclass(frozen=True)
class TokenizationConfig:
    """Everything that changes the stored token lists (k1/b do not: they apply at load)."""

    title_boost: int
    brand_boost: int
    stemming: bool


def document_tokens(product: Product, config: TokenizationConfig) -> list[str]:
    fields = product_text_fields(product)

    def tok(text: str) -> list[str]:
        return tokenize(text, stemming=config.stemming)

    return [
        *(tok(fields["title"]) * config.title_boost),
        *(tok(fields["brand"]) * config.brand_boost),
        *tok(fields["sku"]),
        *tok(fields["category"]),
        *tok(fields["attributes"]),
        *tok(fields["tags"]),
        *tok(fields["description"]),
    ]


def save_corpus(
    path: Path,
    product_ids: Sequence[str],
    tokens: Sequence[Sequence[str]],
    config: TokenizationConfig,
) -> None:
    payload = {
        "format_version": CORPUS_FORMAT_VERSION,
        "config": asdict(config),
        "product_ids": list(product_ids),
        "tokens": [list(t) for t in tokens],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_corpus(path: Path) -> tuple[list[str], list[list[str]], TokenizationConfig]:
    if not path.is_file():
        raise IndexMissingError(
            f"BM25 corpus not found: {path}", hint="run `uv run shopsearch index`"
        )
    try:
        payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format_version") != CORPUS_FORMAT_VERSION:
            raise ValueError(f"format_version {payload.get('format_version')!r}")
        config = TokenizationConfig(**payload["config"])
        ids = [str(i) for i in payload["product_ids"]]
        tokens = [[str(t) for t in doc] for doc in payload["tokens"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise IndexMismatchError(
            f"BM25 corpus {path} is unreadable or from another version ({exc}).",
            hint="run `uv run shopsearch index --rebuild`",
        ) from None
    if len(ids) != len(tokens):
        raise IndexMismatchError(
            f"BM25 corpus {path} is corrupt.", hint="run `shopsearch index --rebuild`"
        )
    return ids, tokens, config


class BM25Retriever:
    """LexicalRetriever over pre-tokenized documents aligned with ``products``."""

    def __init__(
        self,
        products: Sequence[Product],
        doc_tokens: Sequence[Sequence[str]],
        *,
        k1: float,
        b: float,
    ) -> None:
        if len(products) != len(doc_tokens):
            raise ValueError("products and doc_tokens must align")
        self._products = list(products)
        self._postings: dict[str, list[int]] = {}
        for index, tokens in enumerate(doc_tokens):
            for token in set(tokens):
                self._postings.setdefault(token, []).append(index)
        # BM25Okapi divides by the corpus size: an empty catalog has no index at all.
        self._bm25 = BM25Okapi([list(t) for t in doc_tokens], k1=k1, b=b) if doc_tokens else None

    @property
    def vocabulary(self) -> set[str]:
        return set(self._postings)

    def retrieve(
        self, query_tokens: Sequence[str], filters: SearchFilters, limit: int
    ) -> list[Candidate]:
        if self._bm25 is None or limit <= 0:
            return []
        terms = unique(query_tokens)
        matched = sorted({i for t in terms for i in self._postings.get(t, ())})
        if not filters.is_empty():
            matched = [i for i in matched if product_matches(self._products[i], filters)]
        if not matched:
            return []
        scores = self._bm25.get_batch_scores(terms, matched)
        ranked = sorted(
            zip(matched, scores, strict=True),
            key=lambda pair: (-pair[1], self._products[pair[0]].product_id),
        )
        return [
            Candidate(self._products[index].product_id, rank, float(score))
            for rank, (index, score) in enumerate(ranked[:limit], start=1)
        ]
