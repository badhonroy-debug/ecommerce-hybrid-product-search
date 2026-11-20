from __future__ import annotations

import numpy as np

from shopsearch.interfaces import Candidate, Embedder
from tests.fakes import FakeEmbedder


def test_fake_embedder_satisfies_protocol() -> None:
    assert isinstance(FakeEmbedder(), Embedder)


def test_fake_embedder_is_deterministic_and_normalized() -> None:
    embedder = FakeEmbedder(dim=16)
    a, b = embedder.embed_documents(["wireless mouse", "wireless mouse"])
    assert np.array_equal(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-6
    query = embedder.embed_query("wireless mouse")
    assert np.allclose(query, a)
    assert (embedder.document_calls, embedder.query_calls) == (1, 1)


def test_candidate_is_frozen() -> None:
    candidate = Candidate(product_id="P1", rank=1, score=2.5)
    assert candidate == Candidate("P1", 1, 2.5)
