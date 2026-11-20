from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cohere
import httpx
import pytest
import yaml
from cohere.core.api_error import ApiError

from shopsearch.config import Settings
from shopsearch.errors import ModelLoadError, RerankerError
from shopsearch.factory import build_cohere_reranker, build_rerankers
from shopsearch.models import Product, RerankProvider
from shopsearch.retrieval.rerankers import (
    CohereCache,
    CohereReranker,
    LocalCrossEncoderReranker,
    NoopReranker,
    is_retryable,
    rerank_text,
    rerank_yaml,
)


def _product(pid: str, title: str, **overrides: Any) -> Product:
    data: dict[str, Any] = {
        "product_id": pid, "sku": f"THM-HOM-{10000 + int(pid[1:])}", "title": title,
        "brand": "Thermora", "category": "home & kitchen", "subcategory": "travel mugs",
        "price": 24.99, "currency": "USD", "rating": 4.6, "review_count": 9, "in_stock": True,
        "attributes": {"model": "Air 6", "capacity_oz": 20, "insulated": True, "leakproof": False},
        "description": "Double-wall vacuum walls hold heat. Fits most cup holders.", "tags": [],
    }  # fmt: skip
    data.update(overrides)
    return Product(**data)


MUG = _product("P1", "Thermora Air 6 20 oz Insulated Travel Mug, Black")
DESK = _product("P2", "Lumberly Oslo 3 Oak Desk", brand="Lumberly", category="furniture")
PRODUCTS = [MUG, DESK]


# ------------------------------------------------------------------ document formats (SPEC §10)
def test_rerank_text_format() -> None:
    assert rerank_text(MUG, 256) == (
        "Thermora Air 6 20 oz Insulated Travel Mug, Black. Brand: Thermora. "
        "Category: home & kitchen. Price: 24.99. capacity oz: 20, insulated. "
        "Double-wall vacuum walls hold heat. Fits most cup holders."
    )


def test_rerank_text_truncates_to_max_tokens() -> None:
    truncated = rerank_text(MUG, 5)
    assert truncated == "Thermora Air 6 20 oz"
    assert len(rerank_text(MUG, 1000).split()) < 1000


def test_rerank_yaml_round_trips() -> None:
    data = yaml.safe_load(rerank_yaml(MUG))
    assert data["title"] == MUG.title
    assert data["price"] == 24.99
    assert data["attributes"] == {"capacity_oz": 20, "insulated": True, "leakproof": False}
    assert "model" not in data["attributes"]


def test_noop_keeps_input_order() -> None:
    scores = NoopReranker().rerank("anything", PRODUCTS * 2)
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == 4


# ------------------------------------------------------------------ local cross-encoder
class RecordingCrossEncoder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(
        self, query: str, documents: Iterable[str], batch_size: int = 64, **kw: Any
    ) -> Iterable[float]:
        docs = list(documents)
        self.calls.append((query, docs, batch_size))
        return [float(len(d)) for d in docs]


def test_local_reranker_is_lazy_and_scores_in_order() -> None:
    built: list[RecordingCrossEncoder] = []

    def factory() -> RecordingCrossEncoder:
        built.append(RecordingCrossEncoder())
        return built[-1]

    reranker = LocalCrossEncoderReranker(
        "m", cache_dir=Path("unused"), max_doc_tokens=8, batch_size=7, model_factory=factory
    )
    assert not reranker.loaded
    assert reranker.rerank("q", []) == []
    assert built == []  # nothing to score: no model load
    scores = reranker.rerank("mug", PRODUCTS)
    (model,) = built
    query, docs, batch = model.calls[0]
    assert (query, batch) == ("mug", 7)
    assert docs == [rerank_text(MUG, 8), rerank_text(DESK, 8)]
    assert scores == [float(len(docs[0])), float(len(docs[1]))]
    reranker.rerank("mug", PRODUCTS)
    assert len(built) == 1  # loaded once


def test_local_reranker_load_errors_are_wrapped() -> None:
    def broken() -> RecordingCrossEncoder:
        raise OSError("offline")

    reranker = LocalCrossEncoderReranker(
        "m", cache_dir=Path("unused"), max_doc_tokens=8, model_factory=broken
    )
    with pytest.raises(ModelLoadError, match="OSError: offline"):
        reranker.load()


# ------------------------------------------------------------------ Cohere
class FakeCohereClient:
    """Raises the queued errors first, then answers with results in relevance order."""

    def __init__(self, errors: list[BaseException] | None = None) -> None:
        self.errors = list(errors or [])
        self.requests: list[dict[str, Any]] = []

    def rerank(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        docs = kwargs["documents"]
        scored = [(i, 1.0 if "Mug" in d else 0.1) for i, d in enumerate(docs)]
        scored.sort(key=lambda pair: -pair[1])  # Cohere returns most relevant first
        return SimpleNamespace(
            results=[SimpleNamespace(index=i, relevance_score=s) for i, s in scored]
        )


def _cohere(
    client: FakeCohereClient,
    *,
    cache_path: Path | None = None,
    doc_format: str = "text",
    sleeps: list[float] | None = None,
) -> CohereReranker:
    recorded = sleeps if sleeps is not None else []
    return CohereReranker(
        "test-key", model="rerank-v5.0-pro", doc_format=doc_format, timeout_s=10,
        max_doc_tokens=256, cache=CohereCache(cache_path), client_factory=lambda: client,
        sleep=recorded.append,
    )  # fmt: skip


def test_cohere_maps_results_back_to_input_order() -> None:
    client = FakeCohereClient()
    reranker = _cohere(client)
    assert reranker.rerank("coffee", [DESK, MUG]) == [0.1, 1.0]
    (request,) = client.requests
    assert request["model"] == "rerank-v5.0-pro"
    assert request["top_n"] == 2
    assert request["max_tokens_per_doc"] == 256
    assert request["request_options"]["max_retries"] == 0  # our backoff, not the SDK's
    assert request["documents"] == [rerank_text(DESK, 256), rerank_text(MUG, 256)]


def test_cohere_429_then_success_with_exponential_backoff() -> None:
    sleeps: list[float] = []
    client = FakeCohereClient([
        cohere.TooManyRequestsError(body={"message": "slow down"}),
        cohere.TooManyRequestsError(body={"message": "slow down"}),
    ])  # fmt: skip
    reranker = _cohere(client, sleeps=sleeps)
    assert reranker.rerank("coffee", PRODUCTS) == [1.0, 0.1]
    assert reranker.api_calls == 3
    assert len(sleeps) == 2
    assert 0.5 <= sleeps[0] <= 0.5 * 1.25
    assert 1.0 <= sleeps[1] <= 1.0 * 1.25  # doubles each retry (+ up to 25% jitter)


def test_cohere_5xx_exhausts_retries() -> None:
    errors: list[BaseException] = [ApiError(status_code=503, body="unavailable") for _ in range(10)]
    reranker = _cohere(FakeCohereClient(errors))
    with pytest.raises(RerankerError, match="after 4 attempt"):
        reranker.rerank("coffee", PRODUCTS)
    assert reranker.api_calls == 4  # 1 + COHERE_MAX_RETRIES


def test_cohere_timeouts_are_retried_but_auth_errors_are_not() -> None:
    timeout_then_ok = FakeCohereClient([httpx.ReadTimeout("slow")])
    assert _cohere(timeout_then_ok).rerank("coffee", PRODUCTS) == [1.0, 0.1]
    unauthorized = _cohere(FakeCohereClient([ApiError(status_code=401, body="bad key")]))
    with pytest.raises(RerankerError, match="after 1 attempt"):
        unauthorized.rerank("coffee", PRODUCTS)
    assert unauthorized.api_calls == 1


@pytest.mark.parametrize(
    ("exc", "retry"),
    [
        (ApiError(status_code=429, body=""), True),
        (ApiError(status_code=500, body=""), True),
        (ApiError(status_code=504, body=""), True),
        (ApiError(status_code=400, body=""), False),
        (ApiError(status_code=401, body=""), False),
        (httpx.ConnectError("reset"), True),
        (ValueError("bug"), False),
    ],
)
def test_is_retryable(exc: BaseException, retry: bool) -> None:
    assert is_retryable(exc) is retry


def test_cohere_cache_in_memory_and_on_disk(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "cohere.jsonl"
    first_client = FakeCohereClient()
    first = _cohere(first_client, cache_path=path)
    scores = first.rerank("coffee", PRODUCTS)
    first.rerank("coffee", PRODUCTS)
    assert first.api_calls == 1  # second call served from the cache
    assert path.is_file()
    second_client = FakeCohereClient()
    second = _cohere(second_client, cache_path=path)  # a new process, same cache file
    assert second.rerank("coffee", PRODUCTS) == scores
    assert second.api_calls == 0
    assert second_client.requests == []


def test_cohere_cache_key_depends_on_query_docs_format_and_model() -> None:
    base = CohereCache.key("m", "text", "q", ["a"])
    assert base != CohereCache.key("m", "yaml", "q", ["a"])
    assert base != CohereCache.key("m", "text", "q2", ["a"])
    assert base != CohereCache.key("m", "text", "q", ["b"])
    assert base != CohereCache.key("m2", "text", "q", ["a"])


def test_cohere_yaml_format_sends_yaml() -> None:
    client = FakeCohereClient()
    _cohere(client, doc_format="yaml").rerank("coffee", PRODUCTS)
    assert client.requests[0]["documents"] == [rerank_yaml(MUG), rerank_yaml(DESK)]


# ------------------------------------------------------------------ factory wiring
def test_factory_without_cohere_key(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    assert build_cohere_reranker(settings) is None
    assert set(build_rerankers(settings)) == {RerankProvider.LOCAL, RerankProvider.NONE}


def test_factory_with_cohere_key_builds_lazily(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings(cohere_api_key="test-key-not-real", cohere_doc_format="yaml")
    rerankers = build_rerankers(settings)
    cohere_reranker = rerankers[RerankProvider.COHERE]
    assert isinstance(cohere_reranker, CohereReranker)
    assert cohere_reranker.doc_format == "yaml"
    assert cohere_reranker.api_calls == 0  # nothing contacted at construction
