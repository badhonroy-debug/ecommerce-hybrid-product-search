"""FastAPI layer + /ui page (SPEC §15, D-020, D-024).

Offline: fake embedder and reranker, in-memory Qdrant.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from shopsearch.api import create_app
from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.errors import IndexMissingError
from shopsearch.factory import build_search_service
from shopsearch.indexing import tokenization_config
from shopsearch.models import RerankProvider, SearchFilters
from shopsearch.retrieval.bm25_retriever import document_tokens
from shopsearch.retrieval.dense_retriever import (
    QdrantDenseRetriever,
    dense_document_text,
    write_collection,
)
from shopsearch.retrieval.filters import product_matches
from shopsearch.retrieval.rerankers import NoopReranker
from shopsearch.service import SearchService
from tests.fakes import FakeEmbedder, FakeReranker

PRODUCTS = generate_catalog(200, 42)
BY_ID = {p.product_id: p for p in PRODUCTS}


def _service(settings: Settings) -> SearchService:
    embedder = FakeEmbedder(dim=settings.embedding_dim)
    client = QdrantClient(location=":memory:")
    vectors = embedder.embed_documents([dense_document_text(p) for p in PRODUCTS])
    write_collection(client, PRODUCTS, vectors, settings.embedding_dim)
    config = tokenization_config(settings)
    return build_search_service(
        settings, PRODUCTS, [document_tokens(p, config) for p in PRODUCTS],
        embedder=embedder, dense=QdrantDenseRetriever(client),
        rerankers={RerankProvider.LOCAL: FakeReranker(), RerankProvider.NONE: NoopReranker()},
    )  # fmt: skip


@pytest.fixture
def make_client(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> Iterator[Callable[..., TestClient]]:
    clients: list[TestClient] = []

    def build(factory: Callable[[Settings], SearchService] = _service, **kw: Any) -> TestClient:
        app = create_app(make_settings(embedding_dim=32), service_factory=factory,
                         eval_dir=kw.get("eval_dir", tmp_path / "eval"))  # fmt: skip
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()  # run the lifespan
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)


# ------------------------------------------------------------------ lifecycle / health
def test_lifespan_loads_once_and_health(make_client: Callable[..., TestClient]) -> None:
    calls: list[int] = []

    def counting(settings: Settings) -> SearchService:
        calls.append(1)
        return _service(settings)

    client = make_client(counting)
    for _ in range(3):
        assert client.get("/search", params={"q": "speaker", "mode": "bm25"}).status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["products"] == 200
    assert body["indexes_loaded"] == {"bm25": True, "dense": True}
    assert set(body["models_loaded"]) == {"embedder", "reranker_local"}
    assert calls == [1]


def test_startup_failure_is_reported_not_crashed(make_client: Callable[..., TestClient]) -> None:
    def broken(settings: Settings) -> SearchService:
        raise IndexMissingError("No search index in indexes.", hint="run `uv run shopsearch index`")

    client = make_client(broken)
    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["code"] == "INDEX_MISSING"
    assert health.json()["hint"] == "run `uv run shopsearch index`"
    search = client.get("/search", params={"q": "mouse"})
    assert search.status_code == 503
    assert set(search.json()) == {"error", "code", "request_id", "hint"}
    assert client.get("/ui").status_code == 200  # the page still loads and can show the error


# ------------------------------------------------------------------ search
@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_search_every_mode(make_client: Callable[..., TestClient], mode: str) -> None:
    client = make_client()
    response = client.get("/search", params={"q": "black speaker", "mode": mode, "top_k": 5,
                                              "explain": "true"})  # fmt: skip
    assert response.status_code == 200
    result = response.json()
    assert result["mode"] == mode
    assert len(result["hits"]) == 5
    assert all(h["explanation"] is not None for h in result["hits"])
    assert result["reranked"] is (mode == "hybrid_rerank")


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_every_filter_respected_through_the_api(
    make_client: Callable[..., TestClient], mode: str
) -> None:
    client = make_client()
    brand = PRODUCTS[0].brand
    for params in (
        {"brand": brand.lower()},
        {"category": "electronics"},
        {"min_price": 50},
        {"max_price": 40},
        {"in_stock": "true"},
        {"min_rating": 4.5},
        {"brand": brand, "max_price": 300, "in_stock": "true"},
    ):
        response = client.get(
            "/search", params={"q": "wireless black", "mode": mode, "top_k": 50, **params}
        )
        assert response.status_code == 200, response.text
        result = response.json()
        parsed = SearchFilters(**{k: (v == "true" if v in ("true", "false") else v)
                                  for k, v in params.items()})  # fmt: skip
        for hit in result["hits"]:
            product = BY_ID[hit["product_id"]]
            assert product_matches(product, parsed), (mode, params, hit["product_id"])


def test_exact_sku_and_corrections(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    sku = client.get("/search", params={"q": PRODUCTS[5].sku.lower()}).json()
    assert sku["match_type"] == "exact_sku"
    assert sku["hits"][0]["product_id"] == PRODUCTS[5].product_id
    brand = PRODUCTS[0].brand.lower()
    typo = client.get(
        "/search", params={"q": f"{brand[:-1]} {PRODUCTS[0].subcategory}", "mode": "hybrid"}
    )
    assert typo.json()["corrections"] == [f"showing results for {brand}"]


# ------------------------------------------------------------------ errors
@pytest.mark.parametrize(
    ("params", "status", "code"),
    [
        ({"q": "mouse", "top_k": 0}, 422, "INVALID_REQUEST"),
        ({"q": "mouse", "mode": "magic"}, 422, "INVALID_REQUEST"),
        ({"q": "mouse", "min_rating": 9}, 422, "INVALID_REQUEST"),
        ({}, 422, "INVALID_REQUEST"),
        ({"q": "mouse", "min_price": 50, "max_price": 10}, 400, "INVALID_FILTER"),
        ({"q": "mouse", "brand": "Nordwav"}, 400, "UNKNOWN_BRAND"),
        ({"q": "mouse", "top_k": 51}, 400, "INVALID_TOP_K"),
        ({"q": "?!?"}, 400, "QUERY_PUNCTUATION_ONLY"),
        ({"q": "mouse", "reranker": "cohere"}, 400, "COHERE_KEY_MISSING"),
    ],
)
def test_error_schema(
    make_client: Callable[..., TestClient], params: dict[str, Any], status: int, code: str
) -> None:
    response = make_client().get("/search", params=params)
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error", "code", "request_id", "hint"}
    assert body["code"] == code
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_unknown_brand_hint(make_client: Callable[..., TestClient]) -> None:
    body = make_client().get("/search", params={"q": "mouse", "brand": "Nordwav"}).json()
    assert body["hint"] == "did you mean: Nordwave?"


def test_request_id_is_echoed(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    ok = client.get(
        "/search", params={"q": "speaker", "mode": "bm25"}, headers={"X-Request-ID": "abc123"}
    )
    assert ok.headers["X-Request-ID"] == "abc123"
    bad = client.get("/products/nope", headers={"X-Request-ID": "req-9"})
    assert bad.json()["request_id"] == "req-9"


def test_internal_errors_hide_details(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: SearchService, request: object) -> None:
        raise RuntimeError("secret internal detail at C:\\secret\\path.py")

    monkeypatch.setattr(SearchService, "search", broken)
    response = make_client().get("/search", params={"q": "mouse"})
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "INTERNAL_ERROR"
    assert body["error"] == "Internal server error."
    assert "secret" not in response.text
    assert "Traceback" not in response.text


# ------------------------------------------------------------------ other endpoints
def test_products(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    found = client.get(f"/products/{PRODUCTS[3].product_id}")
    assert found.status_code == 200
    assert found.json()["sku"] == PRODUCTS[3].sku
    missing = client.get("/products/P99999")
    assert missing.status_code == 404
    assert missing.json()["code"] == "PRODUCT_NOT_FOUND"


def test_stats(make_client: Callable[..., TestClient]) -> None:
    stats = make_client().get("/stats").json()
    assert stats["products"] == 200
    assert stats["brands"] == sorted({p.brand for p in PRODUCTS})
    assert stats["config"]["fusion_method"] == "rrf"
    assert stats["rerankers_available"] == ["local", "none"]
    assert "index_manifest" in stats


def test_compare(make_client: Callable[..., TestClient]) -> None:
    columns = make_client().get("/compare", params={"q": "black speaker", "top_k": 3}).json()
    assert [c["mode"] for c in columns] == ["bm25", "dense", "hybrid", "hybrid_rerank"]
    assert all(c["unavailable"] is None and len(c["result"]["hits"]) == 3 for c in columns)


def test_evaluation_endpoint(make_client: Callable[..., TestClient], tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    client = make_client(eval_dir=eval_dir)
    missing = client.get("/evaluation")
    assert missing.status_code == 404
    assert missing.json()["code"] == "EVAL_RESULTS_MISSING"
    eval_dir.mkdir()
    run = {"name": "bm25", "overall": {"ndcg@10": 0.7}, "per_type": {}, "latency_ms": {}}
    (eval_dir / "test_results.json").write_text(
        json.dumps({"created": "now", "final_config": {"overrides": {}, "thresholds": {}},
                    "runs": [run]}), encoding="utf-8",
    )  # fmt: skip
    found = client.get("/evaluation").json()
    assert found["runs"][0]["name"] == "bm25"
    assert found["runs"][0]["zero_result"] is None


# ------------------------------------------------------------------ demo page (D-020)
def test_ui_page_is_self_contained_and_uses_only_existing_endpoints(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client()
    assert client.get("/", follow_redirects=False).headers["location"] == "/ui"
    page = client.get("/ui")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    html = page.text
    assert not re.search(r"https?://", html)  # no external assets: works offline
    assert "innerHTML" not in html  # API text is inserted with textContent only
    called = set(re.findall(r'api\("(/[a-z]+)', html))
    assert called == {"/health", "/stats", "/search", "/compare", "/evaluation"}
    routes = {getattr(r, "path", "") for r in client.app.routes}  # type: ignore[attr-defined]
    assert called <= routes
