"""Optional LLM query expansion with the Claude API (docs/DECISIONS.md D-025).

One request per query returns both expansions, so every mode shares one cached answer:

* ``paraphrases``: N short shopping queries for the same need (multi-query). Each is searched
  with BM25 and dense; every list is fused with RRF.
* ``hypothetical``: a short ideal product listing (HyDE). It is embedded as a *document* and
  searched with dense only.

Answers are cached on disk (JSONL, keyed by model + prompt version + N + query), so evaluation
re-runs and demo repeats cost nothing. Any API failure raises QueryExpansionError; the service
then searches without expansion and says so in a notice.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic

from shopsearch.errors import QueryExpansionError
from shopsearch.interfaces import Expansion

PROMPT_VERSION = "v1"
MAX_TOKENS = 4096
EFFORT = "low"  # short structured output; keeps latency down
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TEXT_CHARS = 300

SYSTEM_PROMPT = """\
You rewrite shopper queries for an online store's product search engine (keyword + vector \
search over product titles and descriptions).

Given one shopper query, return:
- "paraphrases": {n} different short search queries (2-8 words each) for the product the \
shopper wants. Use plain product words a store would put in a listing title: product type, \
key features, materials, use. Rewrite needs and situations into the product that solves them. \
State wants positively: if the shopper says what they want to avoid or replace ("instead of \
X", "without X", "not X"), describe the product that fits instead and leave X out.
- "hypothetical": one short product listing (a title, then one sentence) for an ideal \
matching product.

Never add brands, prices or sizes the shopper did not ask for. If the query is already a \
plain product search, keep its meaning and vary the wording."""

_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "paraphrases": {"type": "array", "items": {"type": "string"}},
        "hypothetical": {"type": "string"},
    },
    "required": ["paraphrases", "hypothetical"],
    "additionalProperties": False,
}


class ExpansionCache:
    """Append-only JSONL cache: key -> {"paraphrases": [...], "hypothetical": str}."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._data: dict[str, Expansion] | None = None

    @staticmethod
    def key(model: str, n: int, query: str) -> str:
        payload = json.dumps([model, PROMPT_VERSION, n, query.strip().lower()], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load(self) -> dict[str, Expansion]:
        if self._data is None:
            self._data = {}
            if self._path is not None and self._path.is_file():
                for line in self._path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        self._data[row["key"]] = Expansion(
                            tuple(row["paraphrases"]), row.get("hypothetical")
                        )
        return self._data

    def get(self, key: str) -> Expansion | None:
        return self._load().get(key)

    def put(self, key: str, value: Expansion) -> None:
        self._load()[key] = value
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            row = {"key": key, "paraphrases": list(value.paraphrases),
                   "hypothetical": value.hypothetical}  # fmt: skip
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _clean(text: object) -> str:
    return " ".join(str(text).split())[:MAX_TEXT_CHARS]


def parse_expansion(raw: str, *, query: str, n: int) -> Expansion:
    """Validate the model's JSON: keep N distinct non-empty paraphrases unlike the query."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise QueryExpansionError(f"query expansion returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("paraphrases"), list):
        raise QueryExpansionError("query expansion returned an unexpected shape")
    seen = {query.strip().lower()}
    paraphrases: list[str] = []
    for item in data["paraphrases"]:
        text = _clean(item)
        if text and text.lower() not in seen:
            seen.add(text.lower())
            paraphrases.append(text)
    hypothetical = _clean(data.get("hypothetical", "")) or None
    return Expansion(tuple(paraphrases[:n]), hypothetical)


ClientFactory = Callable[[], Any]


class ClaudeQueryExpander:
    """Claude API expander. The client is built lazily, on the first uncached query."""

    name = "claude"

    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        n: int,
        timeout_s: float,
        cache: ExpansionCache,
        client_factory: ClientFactory | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key required")
        self.model = model
        self.n = n
        self.cache = cache
        self._timeout = timeout_s
        self._factory = client_factory or (
            lambda: anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=2)
        )
        self._client: Any = None
        self.api_calls = 0

    def _request(self, query: str) -> str:
        if self._client is None:
            self._client = self._factory()
        self.api_calls += 1
        try:
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                betas=[FALLBACK_BETA],
                fallbacks="default",  # on a policy decline, retry on the default fallback model
                system=SYSTEM_PROMPT.format(n=self.n),
                messages=[{"role": "user", "content": query}],
                output_config={
                    "effort": EFFORT,
                    "format": {"type": "json_schema", "schema": _SCHEMA},
                },
            )
        except anthropic.APIConnectionError as exc:
            raise QueryExpansionError(f"Claude API connection failed: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise QueryExpansionError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        if response.stop_reason == "refusal":
            raise QueryExpansionError("query expansion was declined by the model")
        if response.stop_reason == "max_tokens":
            raise QueryExpansionError("query expansion hit max_tokens")
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        if not text:
            raise QueryExpansionError("query expansion returned no text")
        return text

    def expand(self, query: str) -> Expansion:
        key = ExpansionCache.key(self.model, self.n, query)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        expansion = parse_expansion(self._request(query), query=query, n=self.n)
        self.cache.put(key, expansion)
        return expansion

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
