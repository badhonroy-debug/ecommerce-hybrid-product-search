"""The single entry point used by cli.py and api.py (docs/DECISIONS.md D-006).

Search orchestration depends only on the Protocols in interfaces.py (added in phase 3+).
This module also exposes thin functions for generate / index / eval / stats.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.data.golden import generate_golden, load_handwritten
from shopsearch.data.loader import write_jsonl


@dataclass(frozen=True)
class GenerateReport:
    catalog_path: Path
    golden_path: Path
    size: int
    seed: int
    catalog_sha256: str
    golden_sha256: str
    brands: int
    products_by_category: dict[str, int]
    queries_by_type: dict[str, dict[str, int]]  # query_type -> {"dev": n, "test": n}
    skipped_queries: list[str]


def generate_data(
    settings: Settings, *, size: int | None = None, seed: int | None = None
) -> GenerateReport:
    """Generate the catalog and golden queries and write both JSONL files."""
    size = settings.catalog_size if size is None else size
    seed = settings.catalog_seed if seed is None else seed
    products = generate_catalog(size, seed)
    handwritten = load_handwritten(settings.golden_handwritten_path)
    golden = generate_golden(products, seed, handwritten)

    catalog_sha = write_jsonl(settings.catalog_path, products)
    golden_sha = write_jsonl(settings.golden_path, golden.queries)

    by_type: dict[str, dict[str, int]] = {}
    for query in golden.queries:
        counts = by_type.setdefault(query.query_type.value, {"dev": 0, "test": 0})
        counts[query.split] += 1
    return GenerateReport(
        catalog_path=settings.catalog_path,
        golden_path=settings.golden_path,
        size=size,
        seed=seed,
        catalog_sha256=catalog_sha,
        golden_sha256=golden_sha,
        brands=len({p.brand for p in products}),
        products_by_category=dict(sorted(Counter(p.category for p in products).items())),
        queries_by_type=by_type,
        skipped_queries=golden.skipped,
    )
