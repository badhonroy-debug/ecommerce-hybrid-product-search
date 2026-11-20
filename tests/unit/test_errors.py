from __future__ import annotations

import re

import shopsearch.errors as errors_module
from shopsearch.errors import (
    AppError,
    ErrorKind,
    IndexMissingError,
    ModelLoadError,
    RerankerError,
)


def _all_error_classes() -> list[type[AppError]]:
    return [
        obj
        for obj in vars(errors_module).values()
        if isinstance(obj, type) and issubclass(obj, AppError) and not obj.__name__.startswith("_")
    ]


def test_codes_are_upper_snake_and_unique() -> None:
    classes = _all_error_classes()
    codes = [cls.code for cls in classes]
    assert len(classes) > 15
    assert len(codes) == len(set(codes)), "duplicate error codes"
    for code in codes:
        assert re.fullmatch(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)*", code), code


def test_exit_codes_follow_kind() -> None:
    assert IndexMissingError("x").exit_code == 1
    assert IndexMissingError.kind is ErrorKind.USER
    assert ModelLoadError("x").exit_code == 2
    assert RerankerError("x").kind is ErrorKind.SYSTEM


def test_hint_and_details() -> None:
    err = IndexMissingError(
        "No index found", hint="run `shopsearch index`", details={"dir": "indexes"}
    )
    assert str(err) == "No index found (hint: run `shopsearch index`)"
    assert err.details == {"dir": "indexes"}
    assert err.code == "INDEX_MISSING"
