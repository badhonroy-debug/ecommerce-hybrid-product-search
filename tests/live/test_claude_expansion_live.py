"""Real Claude API query expansion (`make test-live`), at most 2 calls per run.

Reads ANTHROPIC_API_KEY from the repo's .env (skipped when unset); nothing is printed. The
answer goes to a temp cache, so a repeat inside the test proves caching without a second call.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from shopsearch.config import Settings, load_settings
from shopsearch.errors import ConfigError
from shopsearch.retrieval.query_expansion import ClaudeQueryExpander, ExpansionCache
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    try:
        settings = load_settings(_env_file=REPO_ROOT / ".env")
    except ConfigError as exc:
        pytest.skip(f"live tests need a valid .env: {exc.message}")
    if settings.anthropic_api_key is None or not settings.anthropic_api_key.get_secret_value():
        pytest.skip("ANTHROPIC_API_KEY is not set")
    return settings


def test_real_expansion_shape_and_cache(live_settings: Settings, tmp_path: Path) -> None:
    key = live_settings.anthropic_api_key
    assert key is not None
    expander = ClaudeQueryExpander(
        key.get_secret_value(),
        model=live_settings.query_expansion_model,
        n=3,
        timeout_s=live_settings.query_expansion_timeout_s,
        cache=ExpansionCache(tmp_path / "expansion.jsonl"),
    )
    try:
        result = expander.expand("work on my feet instead of sitting all day")
        again = expander.expand("work on my feet instead of sitting all day")
    finally:
        expander.close()
    assert expander.api_calls == 1  # the repeat came from the cache
    assert again == result
    assert 1 <= len(result.paraphrases) <= 3
    assert all(2 <= len(p.split()) <= 12 for p in result.paraphrases)
    assert result.hypothetical
    # negation resolved: the paraphrases describe a standing setup, not a chair
    joined = " ".join(result.paraphrases).lower()
    assert "stand" in joined
