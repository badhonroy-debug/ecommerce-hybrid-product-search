"""Deterministic test doubles. No model downloads, no network."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Sequence

import numpy as np

from shopsearch.interfaces import Expansion, Vector
from shopsearch.models import Product

_WORD = re.compile(r"\w+")


class FakeReranker:
    """Scores = number of query words in the product title (+ tiny title-length tiebreak).

    ``fail`` raises on every call; ``delay_s`` sleeps first (to exercise the time limit).
    """

    def __init__(
        self, name: str = "local", *, fail: Exception | None = None, delay_s: float = 0.0
    ) -> None:
        self.name = name
        self.fail = fail
        self.delay_s = delay_s
        self.calls = 0
        self.seen: list[list[str]] = []

    def rerank(self, query: str, products: Sequence[Product]) -> list[float]:
        self.calls += 1
        self.seen.append([p.product_id for p in products])
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail is not None:
            raise self.fail
        words = set(_WORD.findall(query.lower()))
        return [
            len(words & set(_WORD.findall(p.title.lower()))) - len(p.title) / 10_000
            for p in products
        ]


class FakeEmbedder:
    """Bag-of-words hashing embedder: texts sharing words get similar unit vectors.

    Counts calls so tests can assert that a code path did (or did not) embed anything.
    """

    def __init__(self, dim: int = 32, query_prefix: str = "") -> None:
        self._dim = dim
        self.query_prefix = query_prefix
        self.document_calls = 0
        self.query_calls = 0
        self.last_query_text: str | None = None

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> Vector:
        vec = np.zeros(self._dim, dtype=np.float32)
        for word in _WORD.findall(text.lower()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            vec[int.from_bytes(digest[:4], "little") % self._dim] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return vec / norm

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.document_calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        self.query_calls += 1
        self.last_query_text = self.query_prefix + text
        return self._vector(text)


class FakeExpander:
    """Query expansion double: canned answers per query, call counting, optional failure."""

    name = "fake"

    def __init__(
        self,
        answers: dict[str, Expansion] | None = None,
        *,
        fail: Exception | None = None,
    ) -> None:
        self.answers = answers or {}
        self.fail = fail
        self.calls: list[str] = []
        self.api_calls = 0

    def expand(self, query: str) -> Expansion:
        self.calls.append(query)
        self.api_calls += 1
        if self.fail is not None:
            raise self.fail
        return self.answers.get(query, Expansion((f"{query} product",), f"A great {query}."))
