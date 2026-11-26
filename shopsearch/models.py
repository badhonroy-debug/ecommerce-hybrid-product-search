"""Domain and API models (Pydantic v2)."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SKU_PATTERN = re.compile(r"^[A-Z]{3}-[A-Z]{3}-\d{5}$")
AttributeValue = str | int | float | bool


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Product(_Frozen):
    product_id: str = Field(min_length=1)
    sku: str
    title: str = Field(min_length=1)
    brand: str = Field(min_length=1)
    category: str = Field(min_length=1)
    subcategory: str = Field(min_length=1)
    price: float = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    rating: float = Field(ge=1.0, le=5.0)
    review_count: int = Field(ge=0)
    in_stock: bool
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)
    description: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)

    @field_validator("sku")
    @classmethod
    def _sku_format(cls, value: str) -> str:
        if not SKU_PATTERN.match(value):
            raise ValueError(f"SKU {value!r} does not match BRD-CAT-12345")
        return value

    @field_validator("price")
    @classmethod
    def _two_decimals(cls, value: float) -> float:
        if round(value, 2) != value:
            raise ValueError(f"price {value} has more than 2 decimals")
        return value


class SearchMode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class RerankProvider(StrEnum):
    LOCAL = "local"
    COHERE = "cohere"
    NONE = "none"


class ExpansionMode(StrEnum):
    """Optional LLM query expansion (D-025); applies to hybrid modes only."""

    OFF = "off"
    MULTI_QUERY = "multi_query"  # search with N paraphrases too, fuse every list with RRF
    HYDE = "hyde"  # also search dense with a hypothetical ideal product description
    BOTH = "both"


class MatchType(StrEnum):
    EXACT_SKU = "exact_sku"
    SEARCH = "search"


class QueryType(StrEnum):
    EXACT_SKU = "exact_sku"
    PARTIAL_MODEL = "partial_model"
    BRAND_CATEGORY = "brand_category"
    SEMANTIC = "semantic"
    ATTRIBUTE = "attribute"
    FILTERED = "filtered"
    TYPO = "typo"
    SPELLING_VARIANT = "spelling_variant"  # e.g. British spelling ("moisturiser")
    SYNONYM = "synonym"
    ZERO_RESULT = "zero_result"
    ZERO_RESULT_HARD = "zero_result_hard"  # not in catalog, but shares words with it


ZERO_RESULT_TYPES = frozenset({QueryType.ZERO_RESULT, QueryType.ZERO_RESULT_HARD})


class SearchFilters(_Frozen):
    brand: str | None = None
    category: str | None = None
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    in_stock: bool | None = None
    min_rating: float | None = Field(default=None, ge=1.0, le=5.0)

    @model_validator(mode="after")
    def _price_range(self) -> SearchFilters:
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError(
                f"min_price ({self.min_price}) must be <= max_price ({self.max_price})"
            )
        return self

    def is_empty(self) -> bool:
        return all(value is None for value in self.model_dump().values())


class SearchRequest(_Frozen):
    query: str
    mode: SearchMode = SearchMode.HYBRID_RERANK
    filters: SearchFilters = Field(default_factory=SearchFilters)
    top_k: int | None = Field(default=None, ge=1)  # None -> settings.top_k
    reranker: RerankProvider | None = None  # None -> settings.rerank_provider
    expansion: ExpansionMode | None = None  # None -> settings.query_expansion
    explain: bool = False


class Explanation(_Frozen):
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_rrf_contribution: float = 0.0
    dense_rrf_contribution: float = 0.0
    fused_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rank_change: int | None = None  # fused_rank - rerank_rank (positive = moved up)


class SearchHit(_Frozen):
    product_id: str
    sku: str
    title: str
    brand: str
    price: float
    in_stock: bool
    final_score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None
    explanation: Explanation | None = None


class StageLatency(_Frozen):
    analyze: float = 0.0
    expand: float = 0.0
    bm25: float = 0.0
    embed: float = 0.0
    dense: float = 0.0
    fusion: float = 0.0
    rerank: float = 0.0


class SearchResult(_Frozen):
    hits: list[SearchHit]
    mode: SearchMode
    match_type: MatchType
    corrections: list[str] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    reranked: bool = False
    reranker: str | None = None  # provider that produced the final order (hybrid_rerank only)
    rerank_skipped_reason: str | None = None
    # abstention (D-026): the best rerank score is below the dev-tuned threshold
    weak_match: bool = False
    # filters read from the query text ("under $50", "in stock"), already applied (D-027)
    query_filters: SearchFilters | None = None
    # extra searches from LLM query expansion (D-025): paraphrases and/or a HyDE description
    expansions: list[str] = Field(default_factory=list)
    stage_latency_ms: StageLatency = Field(default_factory=StageLatency)
    total_ms: float = 0.0


class GoldenQuery(_Frozen):
    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    query_type: QueryType
    filters: SearchFilters | None = None
    relevant: dict[str, Literal[1, 2]] = Field(default_factory=dict)
    split: Literal["dev", "test"]

    @model_validator(mode="after")
    def _labels_match_type(self) -> GoldenQuery:
        if self.query_type in ZERO_RESULT_TYPES and self.relevant:
            raise ValueError(f"{self.query_type} queries must have no relevant products")
        if self.query_type not in ZERO_RESULT_TYPES and not self.relevant:
            raise ValueError(f"{self.query_type} query needs at least one relevant product")
        return self
