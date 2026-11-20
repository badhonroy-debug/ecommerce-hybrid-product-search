"""Real fastembed model tests (`make test-model`). Downloads bge-small-en-v1.5 (~67 MB) once.

These read FASTEMBED_CACHE_PATH from the repo's .env (nothing is printed) and are excluded from
the default `pytest` run by the `model` marker.
"""

from __future__ import annotations

import numpy as np
import pytest

from shopsearch.config import Settings, load_settings
from shopsearch.errors import ConfigError
from shopsearch.factory import build_embedder
from shopsearch.retrieval.embedder import FastEmbedEmbedder
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def real_settings() -> Settings:
    try:
        return load_settings(_env_file=REPO_ROOT / ".env")
    except ConfigError as exc:
        pytest.skip(f"model tests need a valid .env: {exc.message}")


@pytest.fixture(scope="module")
def embedder(real_settings: Settings) -> FastEmbedEmbedder:
    built = build_embedder(real_settings)
    assert isinstance(built, FastEmbedEmbedder)  # not the test fake
    return built


def test_cache_dir_is_the_configured_one(
    real_settings: Settings, embedder: FastEmbedEmbedder
) -> None:
    embedder.embed_query("warm up")
    cache = real_settings.fastembed_cache_path
    assert cache.is_dir()
    assert any(cache.iterdir()), "model files should be in FASTEMBED_CACHE_PATH"


def test_dimension_and_normalization(embedder: FastEmbedEmbedder) -> None:
    vectors = embedder.embed_documents(["Nordwave MX-400 Wireless Mouse", "Oak desk"])
    assert [v.shape for v in vectors] == [(384,), (384,)]
    for v in vectors:
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5


def test_semantic_sanity(embedder: FastEmbedEmbedder) -> None:
    query = embedder.embed_query("something to keep coffee hot all morning")
    mug, keyboard = embedder.embed_documents(
        [
            "Thermora Air 6 20 oz Insulated Travel Mug | Double-wall vacuum walls hold heat.",
            "Kelvra RV-440 Wireless Mechanical Backlit Keyboard | Crisp tactile switches.",
        ]
    )
    assert float(query @ mug) > float(query @ keyboard) + 0.05


def test_installed_fastembed_adds_no_query_prefix(real_settings: Settings) -> None:
    """D-002, empirically: query_embed(x) == embed(x) here, so our prefix is the only one."""
    from fastembed import TextEmbedding

    model = TextEmbedding(
        model_name=real_settings.embedding_model, cache_dir=str(real_settings.fastembed_cache_path)
    )
    (via_query,) = list(model.query_embed("couch"))
    (via_embed,) = list(model.embed(["couch"]))
    assert np.allclose(via_query, via_embed)


def test_local_cross_encoder_ranks_the_obvious_match_first(real_settings: Settings) -> None:
    from shopsearch.factory import build_local_reranker
    from shopsearch.models import Product
    from shopsearch.retrieval.rerankers import LocalCrossEncoderReranker

    reranker = build_local_reranker(real_settings)
    assert isinstance(reranker, LocalCrossEncoderReranker)  # not the test fake

    def product(pid: str, title: str, subcategory: str, description: str) -> Product:
        return Product(
            product_id=pid, sku=f"THM-HOM-{10000 + int(pid[1:])}", title=title, brand="Thermora",
            category="home & kitchen", subcategory=subcategory, price=20.0, currency="USD",
            rating=4.5, review_count=1, in_stock=True, attributes={}, description=description,
        )  # fmt: skip

    mug = product(
        "P1",
        "Thermora Air 6 Insulated Travel Mug",
        "travel mugs",
        "Double-wall vacuum walls keep coffee hot through a long morning commute.",
    )
    blender = product("P2", "Thermora Neo 2 Blender", "blenders", "Crushes ice for smoothies.")
    kettle = product("P3", "Thermora Pro 3S Electric Kettle", "kettles", "Boils water fast.")
    scores = reranker.rerank("something to keep coffee hot all morning", [blender, kettle, mug])
    assert len(scores) == 3
    assert max(range(3), key=lambda i: scores[i]) == 2  # the mug


def test_prefix_changes_the_query_vector(
    real_settings: Settings, embedder: FastEmbedEmbedder
) -> None:
    raw = FastEmbedEmbedder(
        real_settings.embedding_model, dim=384, cache_dir=real_settings.fastembed_cache_path,
        query_prefix="",
    )  # fmt: skip
    with_prefix = embedder.embed_query("couch")
    without = raw.embed_query("couch")
    assert not np.allclose(with_prefix, without)
