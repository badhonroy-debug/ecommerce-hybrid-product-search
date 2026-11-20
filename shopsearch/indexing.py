"""Build and load the search indexes, guarded by a manifest (SPEC §13 `index`).

The manifest records the catalog hash plus, per index part, everything that shapes what is
stored. Each part (BM25 corpus, dense Qdrant collection) is rebuilt only when it is stale (or on
--rebuild); loading a missing or stale part fails with INDEX_MISSING / INDEX_MISMATCH and a hint.

This module receives an Embedder and a QdrantClient from factory.py; it never constructs them.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from shopsearch.config import Settings
from shopsearch.errors import CatalogEmptyError, IndexMismatchError, IndexMissingError
from shopsearch.interfaces import Embedder
from shopsearch.models import Product
from shopsearch.retrieval.bm25_retriever import (
    CORPUS_FILE,
    DOCUMENT_VERSION,
    TokenizationConfig,
    document_tokens,
    load_corpus,
    save_corpus,
)
from shopsearch.retrieval.dense_retriever import (
    COLLECTION,
    DENSE_DOCUMENT_VERSION,
    collection_size,
    dense_document_text,
    write_collection,
)

MANIFEST_FILE = "manifest.json"
MANIFEST_VERSION = 2  # 2: per-part sections (bm25, dense)
QDRANT_DIR = "qdrant"
_REBUILD_HINT = "run `uv run shopsearch index --rebuild`"


@dataclass(frozen=True)
class PartReport:
    built: bool
    reason: str  # why it was (re)built, or why it was skipped
    seconds: float
    detail: str


@dataclass(frozen=True)
class IndexReport:
    index_dir: Path
    products: int
    bm25: PartReport
    dense: PartReport

    @property
    def built(self) -> bool:
        return self.bm25.built or self.dense.built


def qdrant_path(settings: Settings) -> Path:
    return settings.index_dir / QDRANT_DIR


def tokenization_config(settings: Settings) -> TokenizationConfig:
    return TokenizationConfig(
        title_boost=settings.bm25_title_boost,
        brand_boost=settings.bm25_brand_boost,
        stemming=settings.bm25_stemming,
    )


def bm25_section(settings: Settings) -> dict[str, Any]:
    return {"document_version": DOCUMENT_VERSION, **asdict(tokenization_config(settings))}


def dense_section(settings: Settings) -> dict[str, Any]:
    return {
        "document_version": DENSE_DOCUMENT_VERSION,
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "collection": COLLECTION,
    }


def read_manifest(index_dir: Path) -> dict[str, Any] | None:
    path = index_dir / MANIFEST_FILE
    if not path.is_file():
        return None
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise IndexMismatchError(f"Index manifest {path} is corrupt.", hint=_REBUILD_HINT) from None
    return data


def _write_manifest(settings: Settings, catalog_sha: str, size: int) -> None:
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "catalog_sha256": catalog_sha,
        "catalog_size": size,
        "bm25": bm25_section(settings),
        "dense": dense_section(settings),
        # informational only: the prefix affects queries, not stored vectors
        "info": {
            "embed_query_prefix": settings.embed_query_prefix,
            "built_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        },
    }
    path = settings.index_dir / MANIFEST_FILE
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _staleness(
    manifest: dict[str, Any] | None, catalog_sha: str, part: str, expected: dict[str, Any]
) -> str | None:
    """Why this index part can't be reused, or None if it can."""
    if manifest is None:
        return "no index yet"
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        return "index format changed"
    if manifest.get("catalog_sha256") != catalog_sha:
        return "catalog changed"
    stored = manifest.get(part)
    if stored != expected:
        changed = sorted(
            k for k in expected.keys() | (stored or {}).keys()
            if (stored or {}).get(k) != expected.get(k)
        )  # fmt: skip
        details = ", ".join(
            f"{k}: {(stored or {}).get(k)!r} -> {expected.get(k)!r}" for k in changed
        )
        return f"{part} settings changed ({details})"
    return None


def build_index(
    settings: Settings,
    products: Sequence[Product],
    catalog_sha: str,
    *,
    embedder: Embedder,
    client: QdrantClient,
    rebuild: bool = False,
) -> IndexReport:
    if not products:
        raise CatalogEmptyError(
            "Cannot index an empty catalog.", hint="run `uv run shopsearch generate`"
        )
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(settings.index_dir)

    # ---- BM25 corpus
    started = time.perf_counter()
    corpus_path = settings.index_dir / CORPUS_FILE
    reason = _staleness(manifest, catalog_sha, "bm25", bm25_section(settings))
    if reason is None and not corpus_path.is_file():
        reason = "BM25 corpus file missing"
    if reason is None and rebuild:
        reason = "--rebuild"
    if reason is not None:
        config = tokenization_config(settings)
        tokens = [document_tokens(p, config) for p in products]
        save_corpus(corpus_path, [p.product_id for p in products], tokens, config)
    else:
        _, tokens, _ = load_corpus(corpus_path)
    vocabulary = len({t for doc in tokens for t in doc})
    bm25 = PartReport(
        reason is not None, reason or "unchanged", time.perf_counter() - started,
        f"{vocabulary} terms",
    )  # fmt: skip

    # ---- dense Qdrant collection
    started = time.perf_counter()
    reason = _staleness(manifest, catalog_sha, "dense", dense_section(settings))
    if reason is None and collection_size(client) != len(products):
        reason = "Qdrant collection missing or incomplete"
    if reason is None and rebuild:
        reason = "--rebuild"
    if reason is not None:
        vectors = embedder.embed_documents([dense_document_text(p) for p in products])
        write_collection(client, products, vectors, settings.embedding_dim)
    dense = PartReport(
        reason is not None, reason or "unchanged", time.perf_counter() - started,
        f"{len(products)} vectors x {settings.embedding_dim} dims ({settings.embedding_model})",
    )  # fmt: skip

    if bm25.built or dense.built:
        _write_manifest(settings, catalog_sha, len(products))
    return IndexReport(settings.index_dir, len(products), bm25, dense)


def _require_fresh(
    settings: Settings, catalog_sha: str, part: str, expected: dict[str, Any]
) -> None:
    manifest = read_manifest(settings.index_dir)
    if manifest is None:
        raise IndexMissingError(
            f"No search index in {settings.index_dir}.", hint="run `uv run shopsearch index`"
        )
    reason = _staleness(manifest, catalog_sha, part, expected)
    if reason is not None:
        raise IndexMismatchError(f"Search index is out of date: {reason}.", hint=_REBUILD_HINT)


def load_bm25_tokens(
    settings: Settings, products: Sequence[Product], catalog_sha: str
) -> list[list[str]]:
    """Token lists aligned with ``products``; raises if the index is missing or stale."""
    _require_fresh(settings, catalog_sha, "bm25", bm25_section(settings))
    ids, tokens, _ = load_corpus(settings.index_dir / CORPUS_FILE)
    if ids != [p.product_id for p in products]:
        raise IndexMismatchError(
            "BM25 corpus does not match the catalog's products.", hint=_REBUILD_HINT
        )
    return tokens


def check_dense_index(
    settings: Settings, client: QdrantClient, products: Sequence[Product], catalog_sha: str
) -> None:
    """Raise unless the Qdrant collection matches the catalog and embedding settings."""
    _require_fresh(settings, catalog_sha, "dense", dense_section(settings))
    size = collection_size(client)
    if size != len(products):
        raise IndexMismatchError(
            f"Qdrant collection has {size} points; the catalog has {len(products)} products.",
            hint=_REBUILD_HINT,
        )
