from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from shopsearch.data.generator import generate_catalog
from shopsearch.models import Product, SearchFilters
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    collection_size,
    dense_document_text,
    key_attributes,
    qdrant_filter,
    write_collection,
)
from shopsearch.retrieval.filters import product_matches
from tests.fakes import FakeEmbedder

PRODUCTS = generate_catalog(200, 42)


@pytest.fixture
def retriever() -> Iterator[QdrantDenseRetriever]:
    client = QdrantClient(location=":memory:")
    embedder = FakeEmbedder(dim=64)
    vectors = embedder.embed_documents([dense_document_text(p) for p in PRODUCTS])
    write_collection(client, PRODUCTS, vectors, 64)
    dense = QdrantDenseRetriever(client)
    yield dense
    dense.close()


def _query(text: str) -> Any:
    return FakeEmbedder(dim=64).embed_query(text)


def test_dense_document_text_format() -> None:
    product = Product(
        product_id="P1", sku="NRD-ELE-10001", title="Nordwave MX-400 Wireless Mouse",
        brand="Nordwave", category="computer accessories", subcategory="mice", price=29.99,
        currency="USD", rating=4.5, review_count=3, in_stock=True,
        attributes={"model": "MX-400", "wireless": True, "silent_clicks": False, "dpi": 1600,
                    "color": "black"},
        description="Glides on any desk.", tags=["mice"],
    )  # fmt: skip
    assert key_attributes(product) == "wireless, dpi: 1600, color: black"
    assert dense_document_text(product) == (
        "Nordwave MX-400 Wireless Mouse | Nordwave | computer accessories > mice | "
        "wireless, dpi: 1600, color: black | Glides on any desk."
    )


def test_qdrant_filter_mapping() -> None:
    assert qdrant_filter(SearchFilters()) is None
    built = qdrant_filter(
        SearchFilters(brand="Nordwave", category="electronics", min_price=10, max_price=99,
                      in_stock=True, min_rating=4.0)
    )  # fmt: skip
    assert built is not None
    conditions = {c.key: c for c in built.must or [] if isinstance(c, models.FieldCondition)}
    assert set(conditions) == {"brand", "category", "price", "in_stock", "rating"}
    assert conditions["price"].range == models.Range(gte=10, lte=99)
    assert conditions["rating"].range == models.Range(gte=4.0)
    assert conditions["in_stock"].match == models.MatchValue(value=True)
    only_max = qdrant_filter(SearchFilters(max_price=50))
    assert only_max is not None
    (price,) = only_max.must or []
    assert isinstance(price, models.FieldCondition)
    assert price.range == models.Range(lte=50)


def test_round_trip_ranks_and_payload(retriever: QdrantDenseRetriever) -> None:
    target = PRODUCTS[42]
    hits = retriever.retrieve(_query(dense_document_text(target)), SearchFilters(), 5)
    assert hits[0].product_id == target.product_id  # identical text -> identical vector
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert all(hits[i].score >= hits[i + 1].score for i in range(4))


@pytest.mark.parametrize(
    "filters",
    [
        SearchFilters(brand=PRODUCTS[0].brand),
        SearchFilters(category="electronics"),
        SearchFilters(min_price=50),
        SearchFilters(max_price=40),
        SearchFilters(min_price=20, max_price=60),
        SearchFilters(in_stock=True),
        SearchFilters(in_stock=False),
        SearchFilters(min_rating=4.5),
        SearchFilters(brand=PRODUCTS[0].brand, in_stock=True, max_price=500),
    ],
)
def test_every_filter_matches_the_python_predicate(
    retriever: QdrantDenseRetriever, filters: SearchFilters
) -> None:
    hits = retriever.retrieve(_query("wireless speaker black"), filters, 200)
    expected = {p.product_id for p in PRODUCTS if product_matches(p, filters)}
    assert {h.product_id for h in hits} == expected  # exactly the filtered set, nothing else


def test_filters_excluding_everything_and_limits(retriever: QdrantDenseRetriever) -> None:
    assert retriever.retrieve(_query("x"), SearchFilters(min_price=1e9), 10) == []
    assert retriever.retrieve(_query("x"), SearchFilters(), 0) == []
    assert len(retriever.retrieve(_query("x"), SearchFilters(), 7)) == 7


def test_rewrite_replaces_collection() -> None:
    client = QdrantClient(location=":memory:")
    embedder = FakeEmbedder(dim=16)
    texts = [dense_document_text(p) for p in PRODUCTS]
    write_collection(client, PRODUCTS, embedder.embed_documents(texts), 16)
    write_collection(client, PRODUCTS[:10], embedder.embed_documents(texts[:10]), 16)
    assert collection_size(client) == 10
    with pytest.raises(ValueError, match="align"):
        write_collection(client, PRODUCTS[:2], embedder.embed_documents(texts[:1]), 16)
    client.close()
    assert collection_size(QdrantClient(location=":memory:")) is None
