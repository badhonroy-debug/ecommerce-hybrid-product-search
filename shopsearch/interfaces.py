"""Protocols the service depends on. Concrete classes are built only in factory.py."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from shopsearch.models import Product, SearchFilters

Vector = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Candidate:
    """One retriever hit. ``rank`` starts at 1; ``score`` is the retriever's raw score."""

    product_id: str
    rank: int
    score: float


@runtime_checkable
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector:
        """Embed a query. Implementations add any query prefix exactly once."""
        ...


@runtime_checkable
class LexicalRetriever(Protocol):
    def retrieve(
        self, query_tokens: Sequence[str], filters: SearchFilters, limit: int
    ) -> list[Candidate]: ...


@runtime_checkable
class DenseRetriever(Protocol):
    def retrieve(
        self, query_vector: Vector, filters: SearchFilters, limit: int
    ) -> list[Candidate]: ...


@dataclass(frozen=True, slots=True)
class Expansion:
    """LLM query expansion output (D-025): paraphrases and a hypothetical product text."""

    paraphrases: tuple[str, ...]
    hypothetical: str | None


@runtime_checkable
class QueryExpander(Protocol):
    @property
    def name(self) -> str: ...

    def expand(self, query: str) -> Expansion: ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def rerank(self, query: str, products: Sequence[Product]) -> list[float]:
        """Return one relevance score per product, in input order (higher = better)."""
        ...
