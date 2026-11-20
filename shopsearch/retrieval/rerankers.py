"""Rerankers (SPEC §10; docs/DECISIONS.md D-003, D-004, D-005, D-022).

* LocalCrossEncoderReranker: fastembed TextCrossEncoder (ms-marco MiniLM by default). The model is
  built on first use, because fastembed downloads in ``TextCrossEncoder.__init__`` (checked in
  0.9.1). Scores are raw logits (unbounded).
* CohereReranker: cohere.ClientV2.rerank, with the SDK's own retries off. Our own exponential
  backoff on 429/5xx/transport errors, a per-request timeout, and a disk cache so evaluation reruns
  spend no trial quota. Scores are 0..1.
* NoopReranker: keeps the fused order (RERANK_PROVIDER=none).

The service owns the time limit and the fallback: a reranker that raises or runs too long
leaves the fused order in place, and search never fails because of the reranker.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import yaml

from shopsearch.errors import ModelLoadError, RerankerError
from shopsearch.models import Product
from shopsearch.retrieval.dense_retriever import key_attributes

COHERE_MAX_RETRIES = 3
COHERE_BACKOFF_BASE_S = 0.5


# ------------------------------------------------------------------ document text
def rerank_text(product: Product, max_tokens: int) -> str:
    """SPEC §10 plain-text format, truncated to ``max_tokens`` whitespace tokens."""
    attributes = key_attributes(product)
    attribute_part = f"{attributes}. " if attributes else ""
    text = (
        f"{product.title}. Brand: {product.brand}. Category: {product.category}. "
        f"Price: {product.price:.2f}. {attribute_part}{product.description}"
    )
    words = text.split()
    return text if len(words) <= max_tokens else " ".join(words[:max_tokens])


def rerank_yaml(product: Product) -> str:
    """The product as YAML (Cohere's recommended format for structured data; D-004)."""
    data = {
        "title": product.title,
        "brand": product.brand,
        "category": product.category,
        "subcategory": product.subcategory,
        "price": product.price,
        "attributes": {k: v for k, v in product.attributes.items() if k != "model"},
        "description": product.description,
    }
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True).strip()


# ------------------------------------------------------------------ noop
class NoopReranker:
    name = "none"

    def rerank(self, query: str, products: Sequence[Product]) -> list[float]:
        # descending scores preserve the incoming (fused) order
        return [float(len(products) - i) for i in range(len(products))]


# ------------------------------------------------------------------ in-process memo
class MemoReranker:
    """Memoizes (query, product ids) -> scores in memory.

    Evaluation re-runs identical candidate lists across ablations; this avoids recomputing them.
    Latency of memo hits is ~0, so evaluation reports latency only from first computations.
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = str(getattr(inner, "name", "memo"))
        self._memo: dict[tuple[str, tuple[str, ...]], list[float]] = {}
        self.hits = 0

    def load(self) -> None:
        load = getattr(self.inner, "load", None)
        if callable(load):
            load()

    def rerank(self, query: str, products: Sequence[Product]) -> list[float]:
        key = (query, tuple(p.product_id for p in products))
        if key in self._memo:
            self.hits += 1
            return list(self._memo[key])
        scores: list[float] = list(self.inner.rerank(query, products))
        self._memo[key] = scores
        return list(scores)


# ------------------------------------------------------------------ local cross-encoder
class _CrossEncoderModel(Protocol):
    def rerank(
        self, query: str, documents: Iterable[str], batch_size: int = ..., **kwargs: Any
    ) -> Iterable[float]: ...


def _cross_encoder_factory(model_name: str, cache_dir: Path) -> Callable[[], _CrossEncoderModel]:
    def build() -> _CrossEncoderModel:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        cache_dir.mkdir(parents=True, exist_ok=True)
        model: _CrossEncoderModel = TextCrossEncoder(
            model_name=model_name, cache_dir=str(cache_dir)
        )
        return model

    return build


class LocalCrossEncoderReranker:
    name = "local"

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: Path,
        max_doc_tokens: int,
        batch_size: int = 32,
        model_factory: Callable[[], _CrossEncoderModel] | None = None,
    ) -> None:
        self.model_name = model_name
        self._max_tokens = max_doc_tokens
        self._batch_size = batch_size
        self._factory = model_factory or _cross_encoder_factory(model_name, cache_dir)
        self._model: _CrossEncoderModel | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model (the service calls this outside the rerank time limit)."""
        if self._model is None:
            try:
                self._model = self._factory()
            except Exception as exc:
                raise ModelLoadError(
                    f"Could not load reranker {self.model_name!r}: {type(exc).__name__}: {exc}",
                    hint="check your network connection and FASTEMBED_CACHE_PATH",
                ) from exc

    def rerank(self, query: str, products: Sequence[Product]) -> list[float]:
        if not products:
            return []
        self.load()
        model = self._model
        if model is None:  # pragma: no cover - load() either sets it or raises
            raise ModelLoadError(f"Reranker {self.model_name!r} is not loaded")
        docs = [rerank_text(p, self._max_tokens) for p in products]
        return [float(s) for s in model.rerank(query, docs, batch_size=self._batch_size)]


# ------------------------------------------------------------------ Cohere
class _CohereClient(Protocol):
    def rerank(self, **kwargs: Any) -> Any: ...


def is_retryable(exc: BaseException) -> bool:
    """429 / 5xx API errors and transport errors (timeouts, connection resets) are retried."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    try:
        import httpx
    except ImportError:  # pragma: no cover - httpx ships with cohere
        return False
    return isinstance(exc, httpx.TransportError)


class CohereCache:
    """Append-only JSONL cache: key -> scores (in input order). Survives across runs."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._data: dict[str, list[float]] | None = None

    @staticmethod
    def key(model: str, doc_format: str, query: str, documents: Sequence[str]) -> str:
        payload = json.dumps([model, doc_format, query, list(documents)], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load(self) -> dict[str, list[float]]:
        if self._data is None:
            self._data = {}
            if self._path is not None and self._path.is_file():
                for line in self._path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        self._data[row["key"]] = [float(s) for s in row["scores"]]
        return self._data

    def get(self, key: str) -> list[float] | None:
        return self._load().get(key)

    def put(self, key: str, scores: list[float]) -> None:
        self._load()[key] = scores
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "scores": scores}) + "\n")


class CohereReranker:
    name = "cohere"

    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        doc_format: str,
        timeout_s: float,
        max_doc_tokens: int,
        cache: CohereCache,
        client_factory: Callable[[], _CohereClient] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = COHERE_MAX_RETRIES,
        backoff_base_s: float = COHERE_BACKOFF_BASE_S,
        min_interval_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key:
            raise ValueError("api_key required")
        self.model = model
        self.doc_format = doc_format
        self._timeout = timeout_s
        self._max_tokens = max_doc_tokens
        self.cache = cache
        self._factory = client_factory or self._default_factory(api_key, timeout_s)
        self._client: _CohereClient | None = None
        self._sleep = sleep
        self._max_retries = max_retries
        self._backoff_base = backoff_base_s
        self._min_interval = min_interval_s  # throttle between real calls (trial rate limits)
        self._clock = clock
        self._last_call: float | None = None
        self.api_calls = 0  # real HTTP attempts (for budgets and tests)

    @staticmethod
    def _default_factory(api_key: str, timeout_s: float) -> Callable[[], _CohereClient]:
        def build() -> _CohereClient:
            import cohere

            # ClientV2.rerank has a strict keyword signature; we call it with exactly those kwargs
            return cast(_CohereClient, cohere.ClientV2(api_key=api_key, timeout=timeout_s))

        return build

    def documents(self, products: Sequence[Product]) -> list[str]:
        if self.doc_format == "yaml":
            return [rerank_yaml(p) for p in products]
        return [rerank_text(p, self._max_tokens) for p in products]

    def _call(self, query: str, docs: list[str]) -> list[float]:
        if self._client is None:
            self._client = self._factory()
        attempt = 0
        while True:
            if self._min_interval and self._last_call is not None:
                wait = self._last_call + self._min_interval - self._clock()
                if wait > 0:
                    self._sleep(wait)
            self._last_call = self._clock()
            self.api_calls += 1
            try:
                response = self._client.rerank(
                    model=self.model,
                    query=query,
                    documents=docs,
                    top_n=len(docs),
                    max_tokens_per_doc=self._max_tokens,
                    request_options={
                        "max_retries": 0,
                        "timeout_in_seconds": int(self._timeout) or 1,
                    },
                )
                break
            except Exception as exc:
                if not is_retryable(exc) or attempt >= self._max_retries:
                    raise RerankerError(
                        f"Cohere rerank failed after {attempt + 1} attempt(s): "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                delay = self._backoff_base * (2**attempt) * (1 + random.random() * 0.25)  # noqa: S311
                self._sleep(delay)
                attempt += 1
        scores = [0.0] * len(docs)
        for item in response.results:
            scores[int(item.index)] = float(item.relevance_score)
        return scores

    def rerank(self, query: str, products: Sequence[Product]) -> list[float]:
        if not products:
            return []
        docs = self.documents(products)
        key = CohereCache.key(self.model, self.doc_format, query, docs)
        cached = self.cache.get(key)
        if cached is not None:
            return list(cached)
        scores = self._call(query, docs)
        self.cache.put(key, scores)
        return scores
