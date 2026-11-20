from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from shopsearch.errors import ModelLoadError
from shopsearch.retrieval.embedder import CachedEmbedder, FastEmbedEmbedder
from tests.fakes import FakeEmbedder

PREFIX = "Represent this sentence for searching relevant passages: "


class RecordingModel:
    """Stands in for fastembed.TextEmbedding: records every text it is asked to embed."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.seen: list[str] = []
        self.batch_sizes: list[int] = []

    def embed(
        self, documents: Iterable[str], batch_size: int = 256, **kwargs: Any
    ) -> Iterable[Any]:
        docs = list(documents)
        self.seen.extend(docs)
        self.batch_sizes.append(batch_size)
        return [np.arange(1, self.dim + 1, dtype=np.float64) * (len(d) or 1) for d in docs]


def _embedder(model: RecordingModel, prefix: str = PREFIX, dim: int = 4) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(
        "test-model", dim=dim, cache_dir=Path("unused"), query_prefix=prefix,
        batch_size=16, model_factory=lambda: model,
    )  # fmt: skip


def test_query_prefix_added_exactly_once_and_never_to_documents() -> None:
    model = RecordingModel()
    embedder = _embedder(model)
    embedder.embed_query("comfortable mouse")
    embedder.embed_query(PREFIX + "already prefixed")
    embedder.embed_documents(["Nordwave MX-400 Mouse"])
    assert model.seen == [
        PREFIX + "comfortable mouse",
        PREFIX + "already prefixed",  # not doubled
        "Nordwave MX-400 Mouse",  # documents never get the query prefix
    ]
    assert model.batch_sizes == [16, 16, 16]


def test_empty_prefix_means_raw_queries() -> None:
    model = RecordingModel()
    _embedder(model, prefix="").embed_query("couch")
    assert model.seen == ["couch"]


def test_model_is_built_lazily_on_first_embed() -> None:
    built: list[bool] = []

    def factory() -> RecordingModel:
        built.append(True)
        return RecordingModel()

    embedder = FastEmbedEmbedder("m", dim=4, cache_dir=Path("unused"), model_factory=factory)
    assert not embedder.loaded
    assert built == []  # constructing the embedder must not download anything
    embedder.embed_documents([])
    assert built == []  # nothing to embed -> still no model
    embedder.embed_query("x")
    embedder.embed_query("y")
    assert built == [True]
    assert embedder.loaded


def test_vectors_are_normalized_float32_and_read_only() -> None:
    vector = _embedder(RecordingModel()).embed_query("abc")
    assert vector.dtype == np.float32
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-6
    with pytest.raises(ValueError, match="read-only"):
        vector[0] = 5.0


def test_dimension_mismatch_is_a_clear_error() -> None:
    with pytest.raises(ModelLoadError, match="returned 4-dim vectors but EMBEDDING_DIM=384"):
        _embedder(RecordingModel(dim=4), dim=384).embed_query("x")


def test_model_load_failure_is_wrapped() -> None:
    def broken() -> RecordingModel:
        raise OSError("no network")

    embedder = FastEmbedEmbedder("m", dim=4, cache_dir=Path("unused"), model_factory=broken)
    with pytest.raises(ModelLoadError, match="OSError: no network") as info:
        embedder.embed_query("x")
    assert info.value.hint is not None
    assert "FASTEMBED_CACHE_PATH" in info.value.hint


# ------------------------------------------------------------------ LRU query cache
def test_cache_hits_skip_the_model() -> None:
    inner = FakeEmbedder(dim=8)
    cached = CachedEmbedder(inner, size=1000)
    first = cached.embed_query("couch")
    second = cached.embed_query("couch")
    assert first is second
    assert inner.query_calls == 1
    assert (cached.hits, cached.misses) == (1, 1)
    assert cached.dim == 8


def test_cache_evicts_least_recently_used() -> None:
    inner = FakeEmbedder(dim=8)
    cached = CachedEmbedder(inner, size=2)
    cached.embed_query("a")
    cached.embed_query("b")
    cached.embed_query("a")  # a is now most recent
    cached.embed_query("c")  # evicts b
    cached.embed_query("a")
    assert inner.query_calls == 3  # a, b, c
    cached.embed_query("b")
    assert inner.query_calls == 4


def test_documents_are_not_cached() -> None:
    inner = FakeEmbedder(dim=8)
    cached = CachedEmbedder(inner)
    cached.embed_documents(["x"])
    cached.embed_documents(["x"])
    assert inner.document_calls == 2
