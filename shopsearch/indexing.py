"""Build and load the search indexes, guarded by a manifest (SPEC §13 `index`).

The manifest records the catalog hash and everything that shapes the stored indexes. `index`
skips work when nothing changed (unless --rebuild); loading fails with INDEX_MISSING or
INDEX_MISMATCH (hint: --rebuild) instead of silently searching a stale index.
Phase 3 builds the BM25 corpus; phase 4 adds the dense (Qdrant) part.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shopsearch.config import Settings
from shopsearch.errors import CatalogEmptyError, IndexMismatchError, IndexMissingError
from shopsearch.models import Product
from shopsearch.retrieval.bm25_retriever import (
    CORPUS_FILE,
    DOCUMENT_VERSION,
    TokenizationConfig,
    document_tokens,
    load_corpus,
    save_corpus,
)

MANIFEST_FILE = "manifest.json"
MANIFEST_VERSION = 1
_REBUILD_HINT = "run `uv run shopsearch index --rebuild`"


@dataclass(frozen=True)
class IndexReport:
    index_dir: Path
    built: bool  # False = skipped because nothing changed
    reason: str
    products: int
    vocabulary: int
    seconds: float


def tokenization_config(settings: Settings) -> TokenizationConfig:
    return TokenizationConfig(
        title_boost=settings.bm25_title_boost,
        brand_boost=settings.bm25_brand_boost,
        stemming=settings.bm25_stemming,
    )


def read_manifest(index_dir: Path) -> dict[str, Any] | None:
    path = index_dir / MANIFEST_FILE
    if not path.is_file():
        return None
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise IndexMismatchError(f"Index manifest {path} is corrupt.", hint=_REBUILD_HINT) from None
    return data


def _write_manifest(
    index_dir: Path, catalog_sha: str, size: int, config: TokenizationConfig
) -> None:
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "catalog_sha256": catalog_sha,
        "catalog_size": size,
        "bm25_document_version": DOCUMENT_VERSION,
        "bm25": asdict(config),
        "built_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
    }
    (index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _staleness(
    manifest: dict[str, Any] | None, catalog_sha: str, config: TokenizationConfig
) -> str | None:
    """Why the existing index can't be reused, or None if it can."""
    if manifest is None:
        return "no index yet"
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        return "index format changed"
    if manifest.get("catalog_sha256") != catalog_sha:
        return "catalog changed"
    if manifest.get("bm25_document_version") != DOCUMENT_VERSION:
        return "BM25 document format changed (code update)"
    if manifest.get("bm25") != asdict(config):
        return (
            "BM25 tokenization settings changed "
            f"(index: {manifest.get('bm25')}, now: {asdict(config)})"
        )
    return None


def build_index(
    settings: Settings, products: Sequence[Product], catalog_sha: str, *, rebuild: bool = False
) -> IndexReport:
    started = time.perf_counter()
    if not products:
        raise CatalogEmptyError(
            "Cannot index an empty catalog.", hint="run `uv run shopsearch generate`"
        )
    index_dir = settings.index_dir
    config = tokenization_config(settings)
    reason = _staleness(read_manifest(index_dir), catalog_sha, config)
    if reason is None and not (index_dir / CORPUS_FILE).is_file():
        reason = "BM25 corpus file missing"
    if reason is None and not rebuild:
        _, tokens, _ = load_corpus(index_dir / CORPUS_FILE)
        vocabulary = len({t for doc in tokens for t in doc})
        return IndexReport(index_dir, False, "catalog and settings unchanged", len(products),
                           vocabulary, time.perf_counter() - started)  # fmt: skip

    tokens = [document_tokens(p, config) for p in products]
    index_dir.mkdir(parents=True, exist_ok=True)
    save_corpus(index_dir / CORPUS_FILE, [p.product_id for p in products], tokens, config)
    _write_manifest(index_dir, catalog_sha, len(products), config)
    vocabulary = len({t for doc in tokens for t in doc})
    why = "--rebuild" if rebuild and reason is None else (reason or "")
    return IndexReport(index_dir, True, why, len(products), vocabulary,
                       time.perf_counter() - started)  # fmt: skip


def load_bm25_tokens(
    settings: Settings, products: Sequence[Product], catalog_sha: str
) -> list[list[str]]:
    """Token lists aligned with ``products``; raises if the index is missing or stale."""
    index_dir = settings.index_dir
    manifest = read_manifest(index_dir)
    if manifest is None:
        raise IndexMissingError(
            f"No search index in {index_dir}.", hint="run `uv run shopsearch index`"
        )
    reason = _staleness(manifest, catalog_sha, tokenization_config(settings))
    if reason is not None:
        raise IndexMismatchError(f"Search index is out of date: {reason}.", hint=_REBUILD_HINT)
    ids, tokens, _ = load_corpus(index_dir / CORPUS_FILE)
    if ids != [p.product_id for p in products]:
        raise IndexMismatchError(
            "BM25 corpus does not match the catalog's products.", hint=_REBUILD_HINT
        )
    return tokens
