"""Deterministic test doubles. No model downloads, no network."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from shopsearch.interfaces import Vector

_WORD = re.compile(r"\w+")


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
