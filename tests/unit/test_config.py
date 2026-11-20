from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from shopsearch.config import DEFAULT_QUERY_PREFIX, Settings, load_settings
from shopsearch.errors import ConfigError
from tests.conftest import REPO_ROOT


def test_defaults_match_spec(settings: Settings) -> None:
    assert settings.catalog_size == 1500
    assert settings.catalog_seed == 42
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dim == 384
    assert settings.embed_query_prefix == DEFAULT_QUERY_PREFIX
    assert settings.embed_batch_size == 64
    assert (settings.bm25_k1, settings.bm25_b) == (1.5, 0.75)
    assert (settings.bm25_title_boost, settings.bm25_brand_boost) == (2, 2)
    assert settings.bm25_stemming is False
    assert settings.candidates_per_retriever == 50
    assert settings.rrf_k == 60
    assert settings.fusion_method == "rrf"
    assert settings.convex_alpha == 0.5
    assert settings.rerank_provider == "local"
    assert settings.rerank_candidates == 25
    assert settings.local_rerank_model == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert settings.cohere_api_key is None
    assert settings.cohere_rerank_model == "rerank-v5.0-pro"
    assert settings.cohere_doc_format == "text"
    assert settings.rerank_timeout_s == 10
    assert settings.rerank_max_doc_tokens == 256
    assert (settings.top_k, settings.max_top_k) == (10, 50)
    assert settings.max_query_chars == 200
    assert settings.fuzzy_brand_threshold == 85


def test_missing_cache_path_fails_with_clear_message() -> None:
    with pytest.raises(ConfigError) as info:
        load_settings(_env_file=None)
    assert "FASTEMBED_CACHE_PATH: is required but not set" in info.value.message
    assert info.value.code == "CONFIG_INVALID"
    assert info.value.exit_code == 1


def test_empty_cache_path_env_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "")
    with pytest.raises(ConfigError, match="FASTEMBED_CACHE_PATH"):
        load_settings(_env_file=None)


def test_cache_path_in_system_temp_is_rejected() -> None:
    temp_cache = Path(tempfile.gettempdir()) / "fastembed_cache"
    with pytest.raises(ConfigError, match="must not be inside the system temp dir"):
        load_settings(_env_file=None, fastembed_cache_path=temp_cache)


@pytest.mark.parametrize(
    ("env", "value", "expected"),
    [
        ("FUSION_METHOD", "magic", "FUSION_METHOD"),
        ("RERANK_PROVIDER", "openai", "RERANK_PROVIDER"),
        ("COHERE_DOC_FORMAT", "xml", "COHERE_DOC_FORMAT"),
        ("RRF_K", "0", "RRF_K"),
        ("BM25_B", "1.5", "BM25_B"),
        ("CONVEX_ALPHA", "-0.1", "CONVEX_ALPHA"),
        ("TOP_K", "abc", "TOP_K"),
        ("FUZZY_BRAND_THRESHOLD", "101", "FUZZY_BRAND_THRESHOLD"),
        ("LOG_FORMAT", "xml", "LOG_FORMAT"),
    ],
)
def test_invalid_values_name_the_env_var(
    monkeypatch: pytest.MonkeyPatch, model_cache: Path, env: str, value: str, expected: str
) -> None:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(model_cache))
    monkeypatch.setenv(env, value)
    with pytest.raises(ConfigError) as info:
        load_settings(_env_file=None)
    assert f"  - {expected}:" in info.value.message


def test_top_k_above_max_is_rejected(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="TOP_K"):
        make_settings(top_k=60, max_top_k=50)


def test_weighted_rrf_needs_a_nonzero_weight(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="cannot both be 0"):
        make_settings(fusion_method="weighted_rrf", rrf_weight_bm25=0, rrf_weight_dense=0)


def test_reads_env_file(tmp_path: Path, model_cache: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        f"FASTEMBED_CACHE_PATH={model_cache}\nRRF_K=20\nLOG_LEVEL=debug\n", encoding="utf-8"
    )
    settings = load_settings(_env_file=env_file)
    assert settings.rrf_k == 20
    assert settings.log_level == "DEBUG"
    assert settings.fastembed_cache_path == model_cache


def test_api_key_never_appears_in_repr_or_str(make_settings: Callable[..., Settings]) -> None:
    secret = "sk-test-not-a-real-key-123"
    settings = make_settings(cohere_api_key=secret)
    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert settings.cohere_api_key is not None
    assert settings.cohere_api_key.get_secret_value() == secret


def test_env_example_lists_every_setting() -> None:
    keys = set()
    for line in (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            keys.add(stripped.split("=", 1)[0])
    assert keys == {name.upper() for name in Settings.model_fields}


def test_env_example_has_no_secret_values() -> None:
    for line in (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith(("COHERE_API_KEY=", "FASTEMBED_CACHE_PATH=")):
            assert line.split("=", 1)[1] == ""
