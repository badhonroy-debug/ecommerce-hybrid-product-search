"""The golden set is frozen as git tag golden-v1 (docs/DECISIONS.md D-017).

These hashes must never be updated to make a run pass. Changing the golden queries, their labels,
their splits, or the catalog they were labelled against invalidates every reported metric.
"""

from __future__ import annotations

import hashlib

import pytest

from tests.conftest import REPO_ROOT

FROZEN = {
    "data/golden_handwritten.yaml": (
        "a5fbbc231ae87962fc7b10e0c1c7ed6c84cdd9d8d1ccdb29f34f49ecf38cdbf5"
    ),
    "data/golden_queries.jsonl": (
        "229e2aabcc58c9c5f127c403b168967a5963620a7eaebc13fdb6b73b4fe030e6"
    ),
    "data/catalog.jsonl": "de86d5ce0d90c13fcea9fbc01c650cb7ed1105653a47aae834f2cf77f36f9dfe",
}


@pytest.mark.parametrize(("path", "sha256"), sorted(FROZEN.items()))
def test_golden_files_unchanged(path: str, sha256: str) -> None:
    actual = hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
    assert actual == sha256, f"{path} changed after the golden-v1 freeze"
