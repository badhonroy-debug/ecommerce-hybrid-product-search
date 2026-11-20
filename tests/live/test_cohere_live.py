"""Real Cohere API tests (`make test-live`), protected by a hard budget of 20 calls.

The budget is recorded in the gitignored file `.live_budget.json` at the repo root. A test
reserves its calls before making them and refuses to run if that would exceed the budget.
Delete the file to reset it. Reads COHERE_API_KEY from the repo's .env; nothing is printed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from shopsearch.config import Settings, load_settings
from shopsearch.errors import ConfigError, LiveBudgetExceededError
from shopsearch.models import Product
from shopsearch.retrieval.rerankers import CohereCache, CohereReranker
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.live

BUDGET_FILE = REPO_ROOT / ".live_budget.json"
BUDGET = 20


def _used() -> int:
    if not BUDGET_FILE.is_file():
        return 0
    return int(json.loads(BUDGET_FILE.read_text(encoding="utf-8")).get("calls", 0))


def _record(calls: int) -> None:
    BUDGET_FILE.write_text(
        json.dumps({"calls": _used() + calls, "budget": BUDGET}), encoding="utf-8"
    )


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    try:
        settings = load_settings(_env_file=REPO_ROOT / ".env")
    except ConfigError as exc:
        pytest.skip(f"live tests need a valid .env: {exc.message}")
    if settings.cohere_api_key is None or not settings.cohere_api_key.get_secret_value():
        pytest.skip("COHERE_API_KEY is not set")
    return settings


@pytest.fixture
def reserve() -> Callable[[int], None]:
    def check(calls: int) -> None:
        used = _used()
        if used + calls > BUDGET:
            raise LiveBudgetExceededError(
                f"Live Cohere budget exhausted: {used}/{BUDGET} calls used, {calls} more needed.",
                hint=f"delete {BUDGET_FILE.name} to reset (each run spends trial quota)",
            )

    return check


def _product(pid: str, title: str, description: str) -> Product:
    return Product(
        product_id=pid, sku=f"THM-HOM-{10000 + int(pid[1:])}", title=title, brand="Thermora",
        category="home & kitchen", subcategory="travel mugs", price=20.0, currency="USD",
        rating=4.5, review_count=1, in_stock=True, attributes={}, description=description,
    )  # fmt: skip


def test_real_cohere_rerank_and_cache(
    live_settings: Settings, reserve: Callable[[int], None], tmp_path: Path
) -> None:
    key = live_settings.cohere_api_key
    assert key is not None
    reranker = CohereReranker(
        key.get_secret_value(),
        model=live_settings.cohere_rerank_model,
        doc_format="text",
        timeout_s=live_settings.rerank_timeout_s,
        max_doc_tokens=live_settings.rerank_max_doc_tokens,
        cache=CohereCache(tmp_path / "cohere.jsonl"),  # fresh cache: the first call really goes out
    )
    products = [
        _product("P1", "Thermora Neo 2 Blender", "Crushes ice for smoothies."),
        _product("P2", "Thermora Air 6 Insulated Travel Mug", "Keeps coffee hot for hours."),
        _product("P3", "Thermora Pro 3S Electric Kettle", "Boils water fast."),
    ]
    reserve(1)
    try:
        scores = reranker.rerank("something to keep coffee hot all morning", products)
    finally:
        _record(reranker.api_calls)  # count every real attempt, even failed ones
    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert max(range(3), key=lambda i: scores[i]) == 1  # the mug
    again = reranker.rerank("something to keep coffee hot all morning", products)
    assert again == scores
    assert reranker.api_calls == 1  # served from the cache, no second call
