"""Load and validate catalog / golden JSONL files, and write them deterministically.

Validation collects *every* problem in the file (bad JSON, schema errors, duplicate ids/SKUs,
unknown product ids in labels) and raises one error with a readable report.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from shopsearch.errors import (
    CatalogEmptyError,
    CatalogNotFoundError,
    CatalogValidationError,
    GoldenValidationError,
)
from shopsearch.models import GoldenQuery, Product

MAX_REPORTED_ERRORS = 25


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> str:
    """Write rows as UTF-8 JSON lines with LF endings; return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n" for row in rows
    )
    data = text.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _format_report(path: Path, problems: list[str]) -> str:
    shown = problems[:MAX_REPORTED_ERRORS]
    lines = [f"{path}: {len(problems)} problem(s):", *(f"  - {p}" for p in shown)]
    if len(problems) > len(shown):
        lines.append(f"  ... and {len(problems) - len(shown)} more")
    return "\n".join(lines)


def _read_rows(path: Path, problems: list[str]) -> list[tuple[int, Any]]:
    rows: list[tuple[int, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append((line_no, json.loads(line)))
        except json.JSONDecodeError as exc:
            problems.append(f"line {line_no}: invalid JSON ({exc.msg})")
    return rows


def _schema_problems(line_no: int, exc: ValidationError) -> list[str]:
    out = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "<row>"
        out.append(f"line {line_no}: {loc}: {err['msg']}")
    return out


def load_catalog(path: Path, *, allow_empty: bool = False) -> list[Product]:
    if not path.is_file():
        raise CatalogNotFoundError(
            f"Catalog file not found: {path}", hint="run `uv run shopsearch generate`"
        )
    problems: list[str] = []
    products: list[Product] = []
    seen_ids: dict[str, int] = {}
    seen_skus: dict[str, int] = {}
    for line_no, raw in _read_rows(path, problems):
        try:
            product = Product.model_validate(raw)
        except ValidationError as exc:
            problems.extend(_schema_problems(line_no, exc))
            continue
        if product.product_id in seen_ids:
            problems.append(
                f"line {line_no}: duplicate product_id {product.product_id!r} "
                f"(first on line {seen_ids[product.product_id]})"
            )
        else:
            seen_ids[product.product_id] = line_no
        if product.sku in seen_skus:
            problems.append(
                f"line {line_no}: duplicate sku {product.sku!r} "
                f"(first on line {seen_skus[product.sku]})"
            )
        else:
            seen_skus[product.sku] = line_no
        products.append(product)
    if problems:
        raise CatalogValidationError(
            _format_report(path, problems),
            hint="regenerate with `uv run shopsearch generate` or fix the file",
            details={"errors": problems},
        )
    if not products and not allow_empty:
        raise CatalogEmptyError(f"Catalog is empty: {path}", hint="run `uv run shopsearch generate`")
    return products


def load_golden(path: Path, product_ids: Collection[str] | None = None) -> list[GoldenQuery]:
    """Load golden queries; if ``product_ids`` is given, every label must reference one."""
    if not path.is_file():
        raise GoldenValidationError(
            f"Golden query file not found: {path}", hint="run `uv run shopsearch generate`"
        )
    problems: list[str] = []
    queries: list[GoldenQuery] = []
    seen: dict[str, int] = {}
    known = set(product_ids) if product_ids is not None else None
    for line_no, raw in _read_rows(path, problems):
        try:
            query = GoldenQuery.model_validate(raw)
        except ValidationError as exc:
            problems.extend(_schema_problems(line_no, exc))
            continue
        if query.query_id in seen:
            problems.append(f"line {line_no}: duplicate query_id {query.query_id!r}")
        seen.setdefault(query.query_id, line_no)
        if known is not None:
            missing = sorted(pid for pid in query.relevant if pid not in known)
            if missing:
                problems.append(f"line {line_no}: unknown product ids {missing}")
        queries.append(query)
    if problems:
        raise GoldenValidationError(_format_report(path, problems), details={"errors": problems})
    return queries
