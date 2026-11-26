"""Settings. Every tunable lives here (SPEC §3); `.env.example` lists them all.

Use :func:`load_settings` at program start: it turns pydantic's ValidationError into a
:class:`ConfigError` with one readable line per bad setting, named by its env var.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from shopsearch.errors import ConfigError

FusionMethod = Literal["rrf", "weighted_rrf", "convex"]
RerankProviderName = Literal["local", "cohere", "none"]
CohereDocFormat = Literal["text", "yaml"]
QueryExpansionName = Literal["off", "multi_query", "hyde", "both"]
AbstainModeName = Literal["flag", "hide", "off"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LogFormat = Literal["json", "console"]

DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_ignore_empty=True,
        frozen=True,
    )

    # data
    catalog_path: Path = Path("data/catalog.jsonl")
    golden_path: Path = Path("data/golden_queries.jsonl")
    golden_handwritten_path: Path = Path("data/golden_handwritten.yaml")
    probes_path: Path = Path("data/probe_queries.yaml")  # held-out probe set (D-028)
    index_dir: Path = Path("indexes")
    catalog_size: int = Field(default=1500, ge=1)
    catalog_seed: int = 42

    # embeddings
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    embedding_dim: int = Field(default=384, gt=0)
    embed_query_prefix: str = DEFAULT_QUERY_PREFIX
    embed_batch_size: int = Field(default=64, gt=0)
    fastembed_cache_path: Path  # required, no default (never the system temp dir)

    # BM25
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    bm25_title_boost: int = Field(default=2, ge=1)
    bm25_brand_boost: int = Field(default=2, ge=1)
    bm25_stemming: bool = False

    # retrieval + fusion
    candidates_per_retriever: int = Field(default=50, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rrf_weight_bm25: float = Field(default=1.0, ge=0)
    rrf_weight_dense: float = Field(default=1.0, ge=0)
    fusion_method: FusionMethod = "rrf"
    convex_alpha: float = Field(default=0.5, ge=0, le=1)

    # reranking
    rerank_provider: RerankProviderName = "local"
    rerank_candidates: int = Field(default=25, ge=1)
    local_rerank_model: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2", min_length=1)
    cohere_api_key: SecretStr | None = None
    cohere_rerank_model: str = Field(default="rerank-v5.0-pro", min_length=1)
    cohere_doc_format: CohereDocFormat = "text"
    cohere_cache_path: Path = Path(".cache/cohere_rerank.jsonl")  # gitignored; saves trial quota
    rerank_timeout_s: float = Field(default=10.0, gt=0)
    rerank_max_doc_tokens: int = Field(default=256, ge=16)

    # abstention (D-026): the top rerank score vs the per-reranker threshold tuned on dev
    # (docs/eval/final_config.json "thresholds"; a test keeps these defaults in sync)
    abstain_mode: AbstainModeName = "flag"  # flag: keep results, mark weak_match; hide: empty
    abstain_threshold_local: float = -1.5592373609542847
    abstain_threshold_cohere: float = 0.126915615

    # query understanding (D-027): "under $50" / "in stock" in the query text become filters
    parse_query_filters: bool = True

    # optional LLM query expansion (D-025): multi-query paraphrases and/or HyDE, Claude API
    query_expansion: QueryExpansionName = "off"
    anthropic_api_key: SecretStr | None = None
    query_expansion_model: str = Field(default="claude-sonnet-5-5", min_length=1)
    query_expansion_n: int = Field(default=3, ge=1, le=5)
    query_expansion_timeout_s: float = Field(default=30.0, gt=0)
    query_expansion_cache_path: Path = Path(".cache/query_expansion.jsonl")  # gitignored

    # request limits
    top_k: int = Field(default=10, ge=1)
    max_top_k: int = Field(default=50, ge=1)
    max_query_chars: int = Field(default=200, ge=1)
    fuzzy_brand_threshold: int = Field(default=85, ge=0, le=100)

    # logging
    log_level: LogLevel = "INFO"
    log_format: LogFormat = "console"

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value

    @field_validator("fastembed_cache_path")
    @classmethod
    def _cache_not_in_temp(cls, value: Path) -> Path:
        if not str(value).strip():
            raise ValueError("must be set to a persistent folder")
        resolved = value.expanduser().resolve()
        temp = Path(tempfile.gettempdir()).resolve()
        if resolved == temp or temp in resolved.parents:
            raise ValueError(f"must not be inside the system temp dir ({temp})")
        return value

    @model_validator(mode="after")
    def _cross_field(self) -> Settings:
        if self.top_k > self.max_top_k:
            raise ValueError(f"TOP_K ({self.top_k}) must be <= MAX_TOP_K ({self.max_top_k})")
        if self.fusion_method == "weighted_rrf" and (
            self.rrf_weight_bm25 == 0 and self.rrf_weight_dense == 0
        ):
            raise ValueError("RRF_WEIGHT_BM25 and RRF_WEIGHT_DENSE cannot both be 0")
        return self

    def __repr_args__(self) -> Any:  # keep secrets out of repr even if SecretStr changes
        for name, value in super().__repr_args__():
            secret = name in ("cohere_api_key", "anthropic_api_key")
            yield name, ("**********" if secret and value else value)


def _format_validation_error(exc: ValidationError) -> str:
    lines = ["Invalid configuration (check your environment or .env):"]
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ())]
        name = loc[0].upper() if loc else "SETTINGS"
        msg = str(err.get("msg", "invalid value"))
        if err.get("type") == "missing":
            msg = "is required but not set"
        lines.append(f"  - {name}: {msg}")
    return "\n".join(lines)


def load_settings(**overrides: Any) -> Settings:
    """Build Settings from env/.env (plus overrides); raise ConfigError on any problem."""
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        raise ConfigError(
            _format_validation_error(exc),
            hint="copy .env.example to .env and fill in required values",
        ) from None
