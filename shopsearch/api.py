"""FastAPI layer (SPEC §15; docs/DECISIONS.md D-024). A thin wrapper over service.py.

Run: ``uv run uvicorn shopsearch.api:app`` then open http://127.0.0.1:8000/ui

* Indexes and models load once, in the lifespan. If loading fails (e.g. no index yet) the app
  still starts; /health reports 503 and every endpoint answers 503 with the error and a hint.
* Every error uses one schema: {"error", "code", "request_id", "hint"}. No stack traces reach
  clients; unexpected errors are logged server-side with the request id.
* Searches are serialized with a lock: the query cache and local Qdrant client are not
  thread-safe, and this is a single-user demo.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from shopsearch import __version__, service
from shopsearch.config import Settings, load_settings
from shopsearch.errors import (
    AppError,
    ConfigError,
    ErrorKind,
    EvalResultsMissingError,
    IndexMismatchError,
    IndexMissingError,
    ProductNotFoundError,
    RetrieverError,
)
from shopsearch.models import ExpansionMode, Product, RerankProvider, SearchMode, SearchResult
from shopsearch.service import SearchService

log = logging.getLogger("shopsearch.api")
REQUEST_ID_HEADER = "X-Request-ID"
_UNAVAILABLE = (IndexMissingError, IndexMismatchError, ConfigError, RetrieverError)


def _status(exc: AppError) -> int:
    if isinstance(exc, ProductNotFoundError | EvalResultsMissingError):
        return 404
    if isinstance(exc, _UNAVAILABLE):
        return 503
    return 400 if exc.kind is ErrorKind.USER else 500


def _error(
    status: int, message: str, code: str, request: Request, hint: str | None = None
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    return JSONResponse(
        status_code=status,
        content={"error": message, "code": code, "request_id": request_id, "hint": hint},
        headers={REQUEST_ID_HEADER: request_id},
    )


def _page() -> str:
    return resources.files("shopsearch").joinpath("web/index.html").read_text(encoding="utf-8")


def create_app(
    settings: Settings | None = None,
    *,
    service_factory: Callable[[Settings], SearchService] | None = None,
    eval_dir: Path = Path("docs/eval"),
) -> FastAPI:
    """Build the app. Tests pass ``settings`` and a ``service_factory`` with fakes."""
    factory = service_factory or service.open_search_service
    state: dict[str, Any] = {"service": None, "error": None, "settings": None}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            active = settings or load_settings()
            state["settings"] = active
            svc = factory(active)
            svc.warm_up()
            state["service"] = svc
            log.info("search service ready", extra={"products": len(svc.products)})
        except AppError as exc:  # start anyway; /health and every endpoint explain why
            state["error"] = exc
            log.error("search service unavailable: %s", exc)
        yield
        if state["service"] is not None:
            state["service"].close()

    app = FastAPI(
        title="ShopSearch",
        version=__version__,
        description="Hybrid product search: BM25 + dense, RRF fusion, reranking.",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------- middleware & errors
    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = rid
        started = time.perf_counter()
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = rid
        log.info(
            "%s %s -> %s",
            request.method,
            request.url.path,
            response.status_code,
            extra={"request_id": rid, "ms": round((time.perf_counter() - started) * 1000, 1)},
        )
        return response

    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError) -> JSONResponse:
        if exc.kind is ErrorKind.SYSTEM:
            log.error("system error %s: %s", exc.code, exc,
                      extra={"request_id": getattr(request.state, "request_id", None)})  # fmt: skip
        return _error(_status(exc), exc.message, exc.code, request, exc.hint)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        parts = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()) if p not in ("query", "path"))
            parts.append(f"{loc}: {err.get('msg', 'invalid')}")
        return _error(422, "Invalid request: " + "; ".join(parts), "INVALID_REQUEST", request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else f"HTTP_{exc.status_code}"
        return _error(exc.status_code, str(exc.detail), code, request)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception(
            "unhandled error", extra={"request_id": getattr(request.state, "request_id", None)}
        )
        return _error(500, "Internal server error.", "INTERNAL_ERROR", request)

    def svc() -> SearchService:
        if state["service"] is None:
            error = state["error"]
            if isinstance(error, AppError):
                raise error
            raise IndexMissingError(
                "Search service is not loaded.", hint="run `uv run shopsearch index`"
            )
        current: SearchService = state["service"]
        return current

    # ------------------------------------------------------------- endpoints
    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/ui")

    @app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
    def ui() -> HTMLResponse:
        return HTMLResponse(_page())

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        if state["service"] is None:
            error = state["error"]
            message = error.message if isinstance(error, AppError) else "not loaded"
            code = error.code if isinstance(error, AppError) else "NOT_LOADED"
            hint = error.hint if isinstance(error, AppError) else None
            return _error(503, message, code, request, hint)
        return JSONResponse({"status": "ok", "version": __version__, **svc().health()})

    @app.get("/search", response_model=SearchResult)
    def search(
        q: Annotated[str, Query(description="Query text or an exact SKU.")],
        mode: SearchMode = SearchMode.HYBRID_RERANK,
        reranker: RerankProvider | None = None,
        brand: str | None = None,
        category: str | None = None,
        min_price: Annotated[float | None, Query(ge=0)] = None,
        max_price: Annotated[float | None, Query(ge=0)] = None,
        in_stock: bool | None = None,
        min_rating: Annotated[float | None, Query(ge=1, le=5)] = None,
        top_k: Annotated[int | None, Query(ge=1)] = None,
        explain: bool = False,
        expand: Annotated[
            ExpansionMode | None, Query(description="LLM query expansion (hybrid modes).")
        ] = None,
    ) -> SearchResult:
        request = service.build_request(
            q, mode=mode, reranker=reranker, brand=brand, category=category, min_price=min_price,
            max_price=max_price, in_stock=in_stock, min_rating=min_rating, top_k=top_k,
            explain=explain, expansion=expand,
        )  # fmt: skip
        with lock:
            return svc().search(request)

    @app.get("/compare")
    def compare(
        q: Annotated[str, Query(description="Query to run in every mode.")],
        top_k: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> list[dict[str, Any]]:
        with lock:
            columns = svc().compare(q, top_k=top_k)
        return [
            {"mode": c.mode.value, "unavailable": c.unavailable,
             "result": c.result.model_dump(mode="json") if c.result is not None else None}
            for c in columns
        ]  # fmt: skip

    @app.get("/products/{product_id}", response_model=Product)
    def product(product_id: str) -> Product:
        found = svc().product(product_id)
        if found is None:
            raise ProductNotFoundError(f"No product with id {product_id!r}.")
        return found

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        active = state["settings"]
        return {
            **svc().stats(),
            "index_manifest": service.index_manifest(active) if active else None,
        }

    @app.get("/evaluation")
    def evaluation() -> dict[str, Any]:
        summary = service.evaluation_summary(eval_dir)
        if summary is None:
            raise EvalResultsMissingError(
                "No saved test results.", hint="run `uv run shopsearch eval --split test`"
            )
        return summary

    return app


app = create_app()
