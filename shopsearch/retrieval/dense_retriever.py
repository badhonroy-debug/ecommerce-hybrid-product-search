"""Dense retrieval over a local Qdrant collection (SPEC §8; docs/DECISIONS.md D-019).

* Embed text: "{title} | {brand} | {category} > {subcategory} | {key attributes} | {description}".
* Cosine distance on L2-normalized vectors; point id = catalog position, product_id in payload.
* Filters run INSIDE Qdrant (payload filter), before the top-k cut, like BM25's mask.
* Payload indexes (brand, category, price, in_stock, rating) are created as SPEC §8 asks; local
  Qdrant ignores them (it warns so) and does a brute-force scan, which is fine at this size.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from shopsearch.interfaces import Candidate, Vector
from shopsearch.models import Product, SearchFilters

COLLECTION = "products"
DENSE_DOCUMENT_VERSION = 1  # bump when dense_document_text() changes
UPSERT_BATCH = 256
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "brand": models.PayloadSchemaType.KEYWORD,
    "category": models.PayloadSchemaType.KEYWORD,
    "price": models.PayloadSchemaType.FLOAT,
    "in_stock": models.PayloadSchemaType.BOOL,
    "rating": models.PayloadSchemaType.FLOAT,
}


def key_attributes(product: Product) -> str:
    parts = []
    for name, value in product.attributes.items():
        if name == "model":
            continue  # already in the title
        label = name.replace("_", " ")
        if isinstance(value, bool):
            if value:
                parts.append(label)
        else:
            parts.append(f"{label}: {value}")
    return ", ".join(parts)


def dense_document_text(product: Product) -> str:
    return " | ".join(
        [
            product.title,
            product.brand,
            f"{product.category} > {product.subcategory}",
            key_attributes(product),
            product.description,
        ]
    )


def qdrant_filter(filters: SearchFilters) -> models.Filter | None:
    """SearchFilters -> Qdrant payload filter (brand/category already canonicalized)."""
    must: list[models.Condition] = []
    if filters.brand is not None:
        must.append(
            models.FieldCondition(key="brand", match=models.MatchValue(value=filters.brand))
        )
    if filters.category is not None:
        must.append(
            models.FieldCondition(key="category", match=models.MatchValue(value=filters.category))
        )
    if filters.min_price is not None or filters.max_price is not None:
        must.append(
            models.FieldCondition(
                key="price", range=models.Range(gte=filters.min_price, lte=filters.max_price)
            )
        )
    if filters.in_stock is not None:
        must.append(
            models.FieldCondition(key="in_stock", match=models.MatchValue(value=filters.in_stock))
        )
    if filters.min_rating is not None:
        must.append(models.FieldCondition(key="rating", range=models.Range(gte=filters.min_rating)))
    return models.Filter(must=must) if must else None


def _payload(product: Product) -> dict[str, object]:
    return {
        "product_id": product.product_id,
        "brand": product.brand,
        "category": product.category,
        "subcategory": product.subcategory,
        "price": product.price,
        "in_stock": product.in_stock,
        "rating": product.rating,
    }


def write_collection(
    client: QdrantClient, products: Sequence[Product], vectors: Sequence[Vector], dim: int
) -> None:
    """(Re)create the collection and upload all points."""
    if len(products) != len(vectors):
        raise ValueError("products and vectors must align")
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )
    points = [
        models.PointStruct(id=i, vector=[float(x) for x in v], payload=_payload(p))
        for i, (p, v) in enumerate(zip(products, vectors, strict=True))
    ]
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(COLLECTION, points=points[start : start + UPSERT_BATCH], wait=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        for field, schema in PAYLOAD_INDEXES.items():
            client.create_payload_index(COLLECTION, field, field_schema=schema)


def collection_size(client: QdrantClient) -> int | None:
    if not client.collection_exists(COLLECTION):
        return None
    return client.count(COLLECTION, exact=True).count


class QdrantDenseRetriever:
    """DenseRetriever over the Qdrant collection written by write_collection()."""

    def __init__(self, client: QdrantClient) -> None:
        self._client = client

    def retrieve(self, query_vector: Vector, filters: SearchFilters, limit: int) -> list[Candidate]:
        if limit <= 0:
            return []
        response = self._client.query_points(
            COLLECTION,
            query=[float(x) for x in query_vector],
            query_filter=qdrant_filter(filters),
            limit=limit,
            with_payload=["product_id"],
        )
        scored = sorted(
            ((str((p.payload or {})["product_id"]), float(p.score)) for p in response.points),
            key=lambda pair: (-pair[1], pair[0]),  # deterministic ties
        )
        return [Candidate(pid, rank, score) for rank, (pid, score) in enumerate(scored, start=1)]

    def close(self) -> None:
        self._client.close()
