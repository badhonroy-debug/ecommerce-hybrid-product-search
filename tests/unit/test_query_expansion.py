"""Claude query expander (D-025): request shape, parsing, caching, errors. No network."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from shopsearch.errors import QueryExpansionError
from shopsearch.interfaces import Expansion
from shopsearch.retrieval.query_expansion import (
    FALLBACK_BETA,
    ClaudeQueryExpander,
    ExpansionCache,
    parse_expansion,
)


def _response(payload: Any, stop_reason: str = "end_turn") -> SimpleNamespace:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


class FakeClaude:
    """Mimics ``client.beta.messages.create``; records every request."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.closed = False

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


def _expander(tmp_path: Path, client: FakeClaude, n: int = 3) -> ClaudeQueryExpander:
    return ClaudeQueryExpander(
        "test-key-not-real", model="claude-sonnet-5-5", n=n, timeout_s=5,
        cache=ExpansionCache(tmp_path / "expansion.jsonl"), client_factory=lambda: client,
    )  # fmt: skip


GOOD = {"paraphrases": ["sofa", "living room sofa", "sofa"], "hypothetical": "Sofa. A soft sofa."}


def test_request_shape_structured_output_and_fallbacks(tmp_path: Path) -> None:
    client = FakeClaude(_response(GOOD))
    result = _expander(tmp_path, client).expand("couch")
    assert result == Expansion(("sofa", "living room sofa"), "Sofa. A soft sofa.")
    request = client.requests[0]
    assert request["model"] == "claude-sonnet-5-5"
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert request["output_config"]["effort"] == "low"
    assert "thinking" not in request  # Sonnet 5.5: adaptive by default; "disabled" is a 400
    assert "3 different short search queries" in request["system"]
    assert request["messages"] == [{"role": "user", "content": "couch"}]


def test_answers_are_cached_on_disk(tmp_path: Path) -> None:
    client = FakeClaude(_response(GOOD))
    first = _expander(tmp_path, client)
    first.expand("couch")
    first.expand("Couch ")  # same key: trimmed, case-insensitive
    assert first.api_calls == 1
    again = _expander(tmp_path, FakeClaude())  # a new process: read from the JSONL file
    assert again.expand("couch").paraphrases == ("sofa", "living room sofa")
    assert again.api_calls == 0


def test_cache_key_depends_on_model_and_n() -> None:
    keys = {ExpansionCache.key("m1", 3, "q"), ExpansionCache.key("m2", 3, "q"),
            ExpansionCache.key("m1", 2, "q")}  # fmt: skip
    assert len(keys) == 3


def test_parse_drops_duplicates_the_query_itself_and_trims_to_n() -> None:
    raw = json.dumps({"paraphrases": ["couch", " Sofa  bed ", "sofa bed", "", "loveseat", "x"],
                      "hypothetical": "  "})  # fmt: skip
    parsed = parse_expansion(raw, query="Couch", n=2)
    assert parsed == Expansion(("Sofa bed", "loveseat"), None)


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", '{"paraphrases": "sofa"}'])
def test_parse_rejects_bad_shapes(raw: str) -> None:
    with pytest.raises(QueryExpansionError):
        parse_expansion(raw, query="q", n=3)


def _status_error(status: int) -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request, json={"error": {"message": "boom"}})
    cls = anthropic.RateLimitError if status == 429 else anthropic.InternalServerError
    return cls("boom", response=response, body=None)


@pytest.mark.parametrize(
    "failure",
    [
        _response(GOOD, stop_reason="refusal"),
        _response(GOOD, stop_reason="max_tokens"),
        _response("{"),
        _status_error(429),
        _status_error(500),
        anthropic.APIConnectionError(
            request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
    ],
)
def test_failures_raise_query_expansion_error_and_are_not_cached(
    tmp_path: Path, failure: Any
) -> None:
    client = FakeClaude(failure)
    expander = _expander(tmp_path, client)
    with pytest.raises(QueryExpansionError):
        expander.expand("couch")
    assert not (tmp_path / "expansion.jsonl").exists()


def test_client_is_lazy_and_closed(tmp_path: Path) -> None:
    client = FakeClaude(_response(GOOD))
    expander = _expander(tmp_path, client)
    expander.close()  # nothing built yet
    assert not client.closed
    expander.expand("couch")
    expander.close()
    assert client.closed


def test_requires_a_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="api_key"):
        ClaudeQueryExpander("", model="m", n=3, timeout_s=1, cache=ExpansionCache(None))
