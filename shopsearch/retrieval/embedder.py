"""Embedders (docs/DECISIONS.md D-002, D-019).

* FastEmbedEmbedder: fastembed TextEmbedding on CPU/ONNX. The model is constructed on first use,
  because fastembed downloads the model inside ``TextEmbedding.__init__`` even with
  ``lazy_load=True`` (checked in the installed 0.9.1 source). ``cache_dir`` is always passed
  explicitly (never the system temp dir). Queries get EMBED_QUERY_PREFIX added exactly once by
  our code. ``embed`` is used for both queries and documents, so fastembed never adds a prefix of
  its own.
* CachedEmbedder: LRU cache of query embeddings (SPEC §8: size 1000).
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from shopsearch.errors import ModelLoadError
from shopsearch.interfaces import Embedder, Vector


class _TextModel(Protocol):
    def embed(
        self, documents: Iterable[str], batch_size: int = ..., **kwargs: Any
    ) -> Iterable[Any]: ...


def _normalize(vector: Any) -> Vector:
    array: Vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    result: Vector = (array / np.float32(norm)).astype(np.float32) if norm > 0 else array.copy()
    result.setflags(write=False)
    return result


def _fastembed_factory(model_name: str, cache_dir: Path) -> Callable[[], _TextModel]:
    def build() -> _TextModel:
        from fastembed import TextEmbedding  # imported lazily: heavy, and only for real runs

        # Windows without Developer Mode can't symlink; huggingface_hub copies files instead and
        # warns on every download. The copy is fine (D-019), so keep CLI output clean.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        cache_dir.mkdir(parents=True, exist_ok=True)
        model: _TextModel = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
        return model

    return build


class FastEmbedEmbedder:
    def __init__(
        self,
        model_name: str,
        *,
        dim: int,
        cache_dir: Path,
        query_prefix: str = "",
        batch_size: int = 64,
        model_factory: Callable[[], _TextModel] | None = None,
    ) -> None:
        self.model_name = model_name
        self._dim = dim
        self.query_prefix = query_prefix
        self._batch_size = batch_size
        self._factory = model_factory or _fastembed_factory(model_name, cache_dir)
        self._model: _TextModel | None = None

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _get_model(self) -> _TextModel:
        if self._model is None:
            try:
                self._model = self._factory()
            except Exception as exc:  # download / ONNX errors surface as one clear error
                raise ModelLoadError(
                    f"Could not load embedding model {self.model_name!r}: "
                    f"{type(exc).__name__}: {exc}",
                    hint="check your network connection and FASTEMBED_CACHE_PATH",
                ) from exc
        return self._model

    def _embed(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        vectors = [
            _normalize(v) for v in self._get_model().embed(list(texts), batch_size=self._batch_size)
        ]
        if vectors and vectors[0].shape[0] != self._dim:
            raise ModelLoadError(
                f"Model {self.model_name!r} returned {vectors[0].shape[0]}-dim vectors but "
                f"EMBEDDING_DIM={self._dim}.",
                hint="fix EMBEDDING_DIM in .env, then `uv run shopsearch index --rebuild`",
            )
        return vectors

    def with_prefix(self, text: str) -> str:
        """Add the query prefix exactly once (never double-prefix)."""
        if not self.query_prefix or text.startswith(self.query_prefix):
            return text
        return self.query_prefix + text

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed(texts)

    def embed_query(self, text: str) -> Vector:
        return self._embed([self.with_prefix(text)])[0]


class CachedEmbedder:
    """LRU cache of query vectors in front of any Embedder; documents are not cached."""

    def __init__(self, inner: Embedder, size: int = 1000) -> None:
        self.inner = inner
        self._size = size
        self._cache: OrderedDict[str, Vector] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def dim(self) -> int:
        return self.inner.dim

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> Vector:
        if text in self._cache:
            self.hits += 1
            self._cache.move_to_end(text)
            return self._cache[text]
        self.misses += 1
        vector = self.inner.embed_query(text)
        self._cache[text] = vector
        if len(self._cache) > self._size:
            self._cache.popitem(last=False)
        return vector
