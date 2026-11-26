"""Application errors.

Every error has a stable UPPER_SNAKE ``code`` and a ``kind``:
USER errors (bad input, missing index, missing key) map to CLI exit code 1 / HTTP 4xx,
SYSTEM errors (model or backend failure) map to exit code 2 / HTTP 5xx.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import ClassVar


class ErrorKind(StrEnum):
    USER = "user"
    SYSTEM = "system"


class AppError(Exception):
    """Base class. Subclasses set ``code`` and ``kind``; ``hint`` suggests a fix."""

    code: ClassVar[str] = "APP_ERROR"
    kind: ClassVar[ErrorKind] = ErrorKind.SYSTEM

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.details: dict[str, object] = dict(details or {})

    @property
    def exit_code(self) -> int:
        return 1 if self.kind is ErrorKind.USER else 2

    def __str__(self) -> str:
        return f"{self.message} (hint: {self.hint})" if self.hint else self.message


class _UserError(AppError):
    kind: ClassVar[ErrorKind] = ErrorKind.USER


# --- configuration -----------------------------------------------------------------------
class ConfigError(_UserError):
    code = "CONFIG_INVALID"


# --- catalog / golden data -------------------------------------------------------------------
class CatalogNotFoundError(_UserError):
    code = "CATALOG_NOT_FOUND"


class CatalogValidationError(_UserError):
    code = "CATALOG_INVALID"


class CatalogEmptyError(_UserError):
    code = "CATALOG_EMPTY"


class GoldenValidationError(_UserError):
    code = "GOLDEN_INVALID"


# --- query and filters -------------------------------------------------------------------------
class EmptyQueryError(_UserError):
    code = "QUERY_EMPTY"


class QueryTooLongError(_UserError):
    code = "QUERY_TOO_LONG"


class PunctuationOnlyQueryError(_UserError):
    code = "QUERY_PUNCTUATION_ONLY"


class InvalidFilterError(_UserError):
    code = "INVALID_FILTER"


class UnknownBrandError(_UserError):
    code = "UNKNOWN_BRAND"


class UnknownCategoryError(_UserError):
    code = "UNKNOWN_CATEGORY"


class InvalidTopKError(_UserError):
    code = "INVALID_TOP_K"


class ProductNotFoundError(_UserError):
    code = "PRODUCT_NOT_FOUND"


class ModeNotAvailableError(_UserError):
    code = "MODE_NOT_AVAILABLE"


# --- indexes ---------------------------------------------------------------------------------
class IndexMissingError(_UserError):
    code = "INDEX_MISSING"


class IndexMismatchError(_UserError):
    code = "INDEX_MISMATCH"


# --- models / rerankers ----------------------------------------------------------------------
class CohereKeyMissingError(_UserError):
    code = "COHERE_KEY_MISSING"


class AnthropicKeyMissingError(_UserError):
    code = "ANTHROPIC_KEY_MISSING"


class LiveBudgetExceededError(_UserError):
    code = "LIVE_BUDGET_EXCEEDED"


class EvalConfigMissingError(_UserError):
    code = "EVAL_CONFIG_MISSING"


class EvalConfigMismatchError(_UserError):
    code = "EVAL_CONFIG_MISMATCH"


class EvalResultsMissingError(_UserError):
    code = "EVAL_RESULTS_MISSING"


class ModelLoadError(AppError):
    code = "MODEL_LOAD_FAILED"


class RerankerError(AppError):
    code = "RERANKER_FAILED"


class RetrieverError(AppError):
    code = "RETRIEVER_FAILED"


class QueryExpansionError(AppError):
    code = "QUERY_EXPANSION_FAILED"
