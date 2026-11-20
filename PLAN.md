# ShopSearch — Implementation Plan

Status: **approved 2026-11-20**. Q1–Q6 are resolved; see §6 and docs/DECISIONS.md
(SPEC.md was updated to match). SPEC.md stays the source of truth. **A** marks an assumption
you didn't object to.

---

## 1. Understanding

ShopSearch is a local, CPU-only POC of e-commerce product search over a seeded synthetic catalog
(~1,500 fictional products): BM25 (rank_bm25) for exact SKU/brand/model-number matching, dense
retrieval (fastembed `bge-small-en-v1.5` + local Qdrant) for semantic queries, fused with RRF, then
reranked by a cross-encoder (local fastembed by default, Cohere Rerank optionally). The real
deliverable is **measurement**: a labeled golden set (written before retrieval exists) and a
per-query-type evaluation table that shows honestly where BM25 wins, where dense wins, what RRF
fusion gives, and how much reranking adds — including where it doesn't. No LLMs, no Anthropic calls,
no Docker, no torch; default tests are offline.

---

## 2. Assumptions and questions

### 2.1 Library facts I verified (not from memory)

Probed in a throwaway venv in my scratchpad (not the project), with the versions `uv` resolves
today for Python 3.12: **fastembed 0.9.1, rank-bm25 0.2.2, cohere 7.3.1, qdrant-client 1.20.0,
rapidfuzz 3.14.6, onnxruntime 1.32.0**. I'll re-check against the lockfile after `uv add` in phase 1.

**(a) fastembed reranker model names** — `TextCrossEncoder.list_supported_models()` returns:

| model | size | license |
|---|---|---|
| `Xenova/ms-marco-MiniLM-L-6-v2` | 0.08 GB | apache-2.0 |
| `Xenova/ms-marco-MiniLM-L-12-v2` | 0.12 GB | apache-2.0 |
| `BAAI/bge-reranker-base` | 1.04 GB | mit |
| `BAAI/bge-reranker-v2-m3` (+ `-int8`, 0.57 GB) | 2.27 GB | apache-2.0 |
| `jinaai/jina-reranker-v1-tiny-en` / `-turbo-en` | 0.13 / 0.15 GB | apache-2.0 |
| `jinaai/jina-reranker-v2-base-multilingual` | 1.11 GB | cc-by-nc-4.0 |

Both SPEC names exist exactly as written. API: `TextCrossEncoder(model_name, cache_dir=..., threads=..., lazy_load=...)`,
`.rerank(query: str, documents: Iterable[str], batch_size=64) -> Iterable[float]` (scores in input
order; ms-marco scores are **raw logits, unbounded**, not 0–1).

**(b) Does `query_embed` add the BGE query instruction? — No.** For `BAAI/bge-small-en-v1.5` the
handling class is `OnnxTextEmbedding`, whose `query_embed` is inherited unchanged from
`TextEmbeddingBase.query_embed`, which just calls `self.embed([query])`. No prefix is added for queries or
passages. fastembed's own model description says prefixes are "not so necessary" for v1.5.
→ **A:** `EMBED_QUERY_PREFIX` defaults to `"Represent this sentence for searching relevant passages: "`,
added by *our* code to queries only (never to documents), and is part of the query-embedding cache
key and the index manifest. A test checks the prefix is added exactly once.
**Q1:** OK to add "query prefix on/off" as an extra eval ablation (dev split)? It's cheap and answers
the "is it necessary" question with a number.

Also: fastembed falls back to `tempfile.gettempdir()/fastembed_cache` when `FASTEMBED_CACHE_PATH` is
unset (`fastembed/common/utils.py:81`). We will **always pass `cache_dir=` explicitly** from settings
and fail at startup if the setting is missing.

**(c) rank_bm25 IDF for very common terms** (`BM25Okapi._calc_idf`, read from source and run):
- idf = ln((N − df + 0.5)/(df + 0.5)). Terms with **idf < 0** (df > N/2) are replaced by
  `epsilon × average_idf` (epsilon = 0.25).
- Measured on a 10-doc corpus: df=8 → idf **0.347**, df=5 → idf **0.0**, df=4 → idf **0.368**, df=1 → 1.846.
  So it's **non-monotonic**: a term in 80% of docs weighs about as much as one in 40%, and a term in
  *exactly* half the docs scores **0** (it is not floored, only negatives are).
- **Single-document corpus:** all idf negative → average negative → floor is negative → every score
  is **negative** (−0.27 measured).
- **Empty corpus:** `ZeroDivisionError` in `_initialize` (avgdl = x / 0).

These conflict with the SPEC:
- **Q2 (SPEC §8 "drop BM25 hits with score ≤ 0" vs. §16 "single product" edge case):** with the
  rule as written, a 1-product catalog makes BM25 return nothing even for its own SKU-free title, and
  a query whose only term appears in exactly N/2 docs returns nothing. **Recommendation:** drop
  docs that share **no query token** (match mask computed from `doc_freqs`) rather than using the
  score sign; keep "score ≤ 0 → drop" only as a secondary rule. Alternatively keep the SPEC rule and
  document the single-product case as a known limitation. Which do you want?
- **A:** empty catalog is handled before BM25 is built (empty index → empty results / clear
  `CATALOG_EMPTY` error at index time), with a test.
- Test (phase 3) pins the floor/zero/negative behaviour above against the installed version, and
  DECISIONS.md documents it, as SPEC §6 requires.

**(d) Cohere rerank model and SDK call.** The installed SDK's docstrings use `rerank-v5.0-pro`
as the example. Cohere's docs list **`rerank-v5.0-pro` / `rerank-v5.0-fast`** (current),
`rerank-v4.0-pro` / `-fast`, and `rerank-v3.5` (4k context; v4/v5 have 32k).
SDK call (v7.3.1, verified signatures):
```python
co = cohere.ClientV2(api_key=key, timeout=settings.rerank_timeout_s)
resp = co.rerank(
    model=...,
    query=...,
    documents=[str, ...],
    top_n=n,
    max_tokens_per_doc=settings.rerank_max_doc_tokens,
    request_options={"max_retries": 0},
)
# resp.results[i].index (into documents), resp.results[i].relevance_score (0..1)
```
Errors: `cohere.TooManyRequestsError` (429), `InternalServerError`, `ServiceUnavailableError`,
`GatewayTimeoutError`, `UnauthorizedError`, plus httpx timeouts. The SDK retries 2× by default;
**A:** set its retries to 0 and do our own backoff so retries are deterministic, testable, and
counted against the live-test budget.
**Q3:** default `COHERE_RERANK_MODEL` — I recommend `rerank-v5.0-pro` (best quality; one call per
query either way, and eval results are disk-cached). `rerank-v5.0-fast` is the alternative.

### 2.2 Your settings
- `FASTEMBED_CACHE_PATH=D:\techjays\AI-Engineering\dev-cache\fastembed` (set by you in `.env`;
  originally assumed `D:\dev-cache\fastembed`). Goes in your local `.env` only; `.env.example` keeps it as a required placeholder.
- **Q4: Cohere key** — your message still has the template choice
  `{{I have a trial key / I don't have one yet}}`. Which is it? Without a key, everything still works;
  Cohere eval rows and `live` tests are skipped with a notice. If you have one, put it in `.env`
  yourself; I will never read it back, print or commit it.

### 2.3 Other ambiguities in SPEC.md
- **Q5 (layering vs. CLI):** CLAUDE.md says cli.py/api.py call service.py only, but `generate`,
  `index`, `eval`, `stats` aren't search. **A:** service.py exposes thin facade functions for those
  too (`generate_catalog`, `build_index`, `run_evaluation`, `stats`), so the CLI never imports
  generator/indexing/evaluation directly. Concrete retrievers/rerankers/embedder are built only in a
  new `shopsearch/factory.py`.
- **Q6 (zero_result scoring when there is no reranker):** SPEC §14 scores zero_result queries by the
  top hit's *rerank* score below a threshold. For bm25/dense/hybrid there is no rerank score.
  **A:** report zero_result only for rerank modes, with a **per-reranker threshold tuned on dev**
  (ms-marco logits and Cohere 0–1 scores aren't comparable); other modes show "n/a". OK?
- **A (SKU fast path + filters):** if an exact SKU matches but the request's filters exclude that
  product, return empty with a notice (filters are always respected; acceptance criterion 3). The fast path
  applies in every mode. A test asserts no embed/rerank call happens on the fast path (fakes count calls).
- **A (handwritten golden queries):** I'll draft the hand-written half in
  `data/golden_handwritten.yaml` as query + **label rules** (e.g. `subcategory: travel mug,
  attributes.insulated: true → grade 2`), which the generator turns into product_id labels
  deterministically. This keeps labels consistent if the catalog is regenerated and avoids
  hand-labelling 1,500 products. **Please review that file at the end of phase 2** — after that it's
  frozen (CLAUDE.md: never change golden queries or labels to improve metrics).
- **A (dev/test split):** ~50/50 split, stratified by query_type, fixed by seed.
- **A (stemming):** a small in-house suffix stripper (no nltk, no new dependency), alphabetic tokens only,
  flag `BM25_STEMMING=false` by default. This adds a setting that isn't in SPEC §3; I'll log it in DECISIONS.md.
- **A (RERANK_MAX_DOC_TOKENS):** applied as a whitespace-token truncation of the rerank text (an approximation
  of model tokens), and also passed to Cohere as `max_tokens_per_doc`.
- **A (convex fusion):** a doc missing from one list gets 0 for that list after min-max; all-equal
  scores normalize to 1.0 (all-equal is treated as "all equally good"), with a test.
- **A (`--reranker` with a non-rerank mode):** ignored with a notice, not an error.
- **A (live-test budget):** the 20-call budget applies to `pytest -m live`. `eval --compare` Cohere runs
  are separate, disk-cached, and throttled. Cohere runs (superseded by §6): text-vs-yaml ablation on
  **dev**, then one final-config run on **test**; no RERANK_CANDIDATES ablation with Cohere, to save quota.
- **Note (Qdrant local mode):** `QdrantClient(path=...)` takes a file lock (portalocker), so the
  CLI and the running API can't open the same `indexes/` at once. Local mode also does brute-force
  search: payload indexes are accepted (we create them as SPEC says) but don't speed anything up.
  I'll document this. It's irrelevant at 1,500 docs.
- **Note (mypy strict):** rank_bm25 has no type hints. Module-level `ignore_missing_imports` for it
  only, wrapped behind our typed retriever.
- **Note (Windows/make):** the Makefile recipes stay as single `uv run ...` lines so they work whether
  GNU make uses sh or cmd. The directory isn't a git repo yet; phase 1 runs `git init`.

---

## 3. File list

| Path | Purpose |
|---|---|
| `pyproject.toml` | uv project, deps, `shopsearch` script entry, ruff/mypy/pytest config + markers `model`, `live` |
| `uv.lock` | pinned versions |
| `Makefile` | `lint` (ruff check + format check + mypy), `test`, `test-model`, `test-live`, `eval` |
| `.env.example` | every setting from SPEC §3 with defaults, no secrets |
| `.gitignore` | `.env`, `indexes/`, `.cache/`, live-budget file, cohere eval cache, venv |
| `README.md` | setup, Mermaid pipeline, demo, findings, limitations, next steps (phase 7/8) |
| `PROGRESS.md` | phase checklist, deviations, open issues |
| `docs/DECISIONS.md` | decisions log (BM25 boosting, IDF behaviour, query prefix, Q answers…) |
| `docs/EVALUATION.md` | config used + overall and per-query-type tables (test split) |
| `shopsearch/__init__.py` | version |
| `shopsearch/config.py` | `Settings` (pydantic-settings), validation, fail-fast messages |
| `shopsearch/models.py` | Product, SearchRequest, SearchFilters, SearchHit, SearchResult, Explanation, GoldenQuery |
| `shopsearch/errors.py` | `AppError` base + subclasses with UPPER_SNAKE codes, user vs system error kind |
| `shopsearch/interfaces.py` | Protocols: LexicalRetriever, DenseRetriever, Reranker, Embedder |
| `shopsearch/factory.py` | the only place concrete retrievers/embedder/rerankers/Qdrant client are built |
| `shopsearch/log.py` | structured logging (json/console), never logs secrets (not `logging.py`: avoids shadowing the stdlib name) |
| `shopsearch/data/generator.py` | seeded catalog + generated golden queries + materialize handwritten rules |
| `shopsearch/data/vocab.py` | fictional brands, categories, attribute pools, synonym pools, templates |
| `shopsearch/data/loader.py` | load + validate catalog/golden JSONL with an aggregated error report |
| `data/golden_handwritten.yaml` | hand-written paraphrase queries + label rules (reviewed by you, then frozen) |
| `data/catalog.jsonl`, `data/golden_queries.jsonl` | generated, committed |
| `shopsearch/text/tokenizer.py` | SKU/model-number-aware tokenizer, units, stopwords, optional stemming |
| `shopsearch/text/normalize.py` | casing, whitespace, unit normalization, synonym map |
| `shopsearch/text/query_analyzer.py` | validation, SKU detection, fuzzy brand correction (rapidfuzz) |
| `shopsearch/retrieval/filters.py` | filter validation (closest suggestions) + predicate + Qdrant filter builder |
| `shopsearch/retrieval/bm25_retriever.py` | BM25Okapi wrapper, boosted doc tokens, masked filtering, JSON corpus |
| `shopsearch/retrieval/dense_retriever.py` | fastembed embedder + Qdrant collection/search + LRU query cache |
| `shopsearch/retrieval/fusion.py` | rrf, weighted_rrf, convex, deterministic tie-breaks |
| `shopsearch/retrieval/rerankers.py` | LocalCrossEncoderReranker, CohereReranker (retry/cache), NoopReranker |
| `shopsearch/indexing.py` | build BM25 corpus + Qdrant collection, manifest (catalog hash, model, dim, prefix) |
| `shopsearch/service.py` | `SearchService` orchestration + stage timings + facades for CLI/API |
| `shopsearch/evaluation/metrics.py` | hit@k, MRR@k, NDCG@k (graded), recall@k, latency percentiles |
| `shopsearch/evaluation/run_eval.py` | modes/ablations runner, per-type breakdown, markdown writer |
| `shopsearch/cli.py` | Typer app: generate, index, search, compare, eval, stats; exit codes 0/1/2 |
| `shopsearch/api.py` | FastAPI app, lifespan loading, error schema with request_id, serves `/ui` |
| `shopsearch/web/index.html` | demo page (phase 8, D-020): search, compare, explain, results tab |
| `shopsearch/parity/` | (optional, phase 9) LangChain / LlamaIndex equivalents |
| `tests/conftest.py` | autouse network-block fixture, settings fixture with tmp paths, small catalog fixture |
| `tests/fakes.py` | FakeEmbedder (deterministic hashed vectors), FakeReranker (call counting, failure modes), fake Cohere client |
| `tests/unit/test_*.py` | config, errors, generator, loader, tokenizer, normalize, analyzer, filters, bm25, fusion, rerankers, metrics, service |
| `tests/integration/test_pipeline.py` | 200-product catalog → index (FakeEmbedder, `:memory:` Qdrant) → every mode × filters |
| `tests/integration/test_cli.py`, `test_api.py` | CLI via `CliRunner`, API via `TestClient`, with fakes |
| `tests/model/test_real_models.py` | `@pytest.mark.model`: real bge-small + MiniLM, prefix check, smoke search |
| `tests/live/test_cohere_live.py` | `@pytest.mark.live`: real Cohere, 20-call budget file |

---

## 4. Phases

Every phase ends with: `make lint test` (real output shown), PROGRESS.md updated, commit
`phase N: <summary>`, **stop and wait**.

### Phase 1 — Scaffold
- Tasks: `git init`, `uv init` (Python 3.12), `uv add` runtime + dev deps, pyproject tool config,
  Makefile, `.gitignore`, `.env.example`, `config.py`, `errors.py`, `models.py`, `interfaces.py`,
  logging, empty CLI with `--help`, network-block fixture, docs skeletons. Re-verify library
  versions/APIs from the lockfile.
- Tests: settings defaults load; missing `FASTEMBED_CACHE_PATH` / bad enum / `RRF_K<=0` /
  `TOP_K>MAX_TOP_K` fail with clear messages; model validation (price>0, rating range, filter
  min≤max); error codes are UPPER_SNAKE and unique; network fixture actually blocks a socket connect.
- Done when: `make lint test` is green, `uv run shopsearch --help` runs, and grep shows no `.env` is tracked.

### Phase 2 — Generator, loader, golden queries
- Tasks: vocab (≈20 fictional brands, 7 categories, subcategories, attribute schemas, synonym
  pools, description templates), seeded generator incl. one-char-apart model numbers, variants,
  cross-brand near-duplicates; loader with aggregated validation report; generated golden queries
  (no verbatim titles) + handwritten YAML with label rules; ≥80 queries, balanced types, dev/test split;
  `shopsearch generate`.
- Tests: same seed → identical SHA-256 of both files; different seed → different; loader rejects
  duplicate id/sku, missing fields, price ≤0, rating out of range (all reported together); every
  golden label points to an existing product; no generated query equals or contains a full title;
  type counts meet minimums; split stratification; SKU format regex; one-char-apart pairs exist.
- Verify: run `generate`, show counts per category/type, spot-print 10 queries for your review.

### Phase 3 — Tokenizer, query analyzer, BM25, `index` / `search --mode bm25`
- Tasks: tokenizer + normalizer, analyzer (validation, SKU fast path, fuzzy brand), filters,
  BM25 retriever with boosting + filter mask + JSON corpus persistence, indexing manifest
  (BM25 part), service skeleton, CLI `index` and `search` (bm25 mode, `--json`), friendly errors.
- Tests: SPEC §6 tokenizer cases verbatim (`BRD-ELE-10442`, `MX-400` → `mx400`, `27"`/`27 inch`/`27-inch` → `27in`,
  stopwords never removed when containing digits); analyzer rejects empty / too long / punctuation-only /
  control chars, accepts unicode/emoji; fuzzy `nordwav` → `nordwave` above threshold, nothing below;
  **rank_bm25 IDF behaviour pinned** (negative→floor, df=N/2→0, single-doc negative); boosted doc tokens;
  filters mask before top-k; unknown brand → suggestions; SKU fast path makes zero retriever calls; missing SKU → notice;
  stopword-only / digits-only queries; empty catalog; corpus JSON round-trip.
- Verify: `index` then a few `search --mode bm25` queries, shown.

### Phase 4 — Dense retriever, `--mode dense`
- Tasks: Embedder (fastembed, explicit `cache_dir`, query prefix once, batching), Qdrant local
  collection (cosine, normalized vectors, payload indexes), Qdrant filter builder, LRU(1000) query
  cache, manifest gets model/dim/prefix and mismatch detection (`--rebuild` hint), catalog-hash skip.
- Tests (FakeEmbedder + `:memory:`): upsert/search round-trip, every filter respected, cache hits
  don't re-embed, prefix applied exactly once, manifest mismatch error, unchanged hash skips rebuild.
  `model` marker: real bge-small dim = 384, normalized, a semantic sanity query.
- Verify: `make test-model` (downloads ~67 MB to `D:\techjays\AI-Engineering\dev-cache\fastembed`), real `index` + dense searches.

### Phase 5 — Fusion, `--mode hybrid`, `--explain`, `compare`
- Tasks: rrf / weighted_rrf / convex, tie-breaking, service hybrid path, Explanation (ranks per list,
  RRF contributions), Rich output, `compare` side-by-side top-5.
- Tests: hand-computed RRF (k=60, ranks from 1, missing list = 0), weighted variant, convex with
  all-equal guard and missing docs, tie-break by best rank then product_id, duplicate docs appear
  once, top_k > candidates.
- Verify: `compare "comfortable mouse for long work days"` output shown.

### Phase 6 — Rerankers, `--mode hybrid_rerank`
- Tasks: rerank text builder + truncation; Local (lazy load, batch); Cohere (ClientV2, timeout, own
  exponential backoff on 429/5xx, cache keyed by (query, filters, candidate ids), missing-key error);
  Noop; graceful fallback with `reranked=false` + reason; rerank_score + pre-rerank rank kept.
- Tests: only top RERANK_CANDIDATES sent; fallback on exception/timeout returns fused order; fake Cohere
  429→429→success with backoff (sleep injected); 5xx exhausted → fallback; cache hit = no second call;
  missing key → clear error; SKU fast path = zero rerank calls. `model`: real MiniLM ranks an obvious
  match first. `live`: one real Cohere call, budget file enforced.
- Verify: acceptance criterion 1 run end-to-end from a clean `indexes/`.

### Phase 7 — Evaluation, ablations, docs
- Tasks: metrics, eval runner (all SPEC §14 modes + ablations + optional query-prefix ablation),
  dev-only tuning, final test-split table, zero_result section, latency p50/p95 per stage, Cohere disk
  cache, EVALUATION.md, DECISIONS.md, README (Mermaid, findings, limitations, next steps).
- Tests: hand-computed hit@k, MRR@k, graded NDCG@k, recall@k, empty-relevant handling, percentile
  calc; eval runner on the small fixture catalog with fakes; markdown writer produces the table.
- Verify: `uv run shopsearch eval --split test --compare` real output, EVALUATION.md committed;
  honest explanation wherever hybrid/rerank doesn't win.

### Phase 8 — FastAPI + demo page (`/ui`, D-020)
- Tasks: lifespan loads indexes/models once; `/search`, `/products/{id}`, `/health`, `/stats`;
  error schema `{error, code, request_id}`; no stack traces. Demo page `shopsearch/web/index.html`
  served at `/ui`: search + filters, 4-column compare (bm25/dense/hybrid/hybrid_rerank) with
  rank changes, explain toggle, notices/corrections/latency, read-only results tab (phase 7
  table). Plain JS, no build step, no new dependencies, API-only.
- UI tests: `/ui` served with the right content type; the page references no external URLs
  (works offline); every API call the page makes is covered by API tests.
- Tests (TestClient + fakes): param validation → 422 in our schema, unknown product → 404, filters
  respected, health reflects load state, internal error hides traceback, request_id echoed.
- Verify: `uv run uvicorn shopsearch.api:app` + a real request, shown.

### Phase 9 — (Optional) Framework parity
- Tasks: `uv add --optional frameworks ...`; re-verify EnsembleRetriever / BM25Retriever /
  QueryFusionRetriever APIs in the installed versions first; same catalog + embeddings; top-10 overlap
  + metrics in EVALUATION.md.
- Tests: skipped unless extra installed; overlap computation unit-tested.

---

## 5. Risks

| Risk | Mitigation |
|---|---|
| Golden set unfairly favours one retriever (e.g. titles copied → BM25 wins) | Generated queries built from attributes/synonyms, test for no verbatim titles; you review the handwritten file before freezing |
| Labels too sparse (relevant items missed → metrics understate dense) | Rule-based labels cover all matching products; grade-1 for acceptable alternatives; spot-check pools in phase 2 |
| rank_bm25 IDF quirks (non-monotone floor, zero at df=N/2, negative on tiny corpora) | Pinned by tests; Q2 decision; documented |
| Accidental model download / network in default tests | Autouse socket block; fakes everywhere; real models only under `model` marker; `cache_dir` always explicit |
| Cohere trial rate limits/quota | Own backoff, disk cache for eval, 20-call live budget, test-split-only Cohere eval, skip cleanly with no key |
| Secret leakage | `.env` gitignored from the first commit; key held as `SecretStr`; never logged; pre-commit check `git ls-files` shows no `.env` |
| Overfitting tuning to the test split | Tuning commands only accept `--split dev`; test split run once for the final table |
| Library API drift (langchain/llama-index especially) | Verify signatures in the installed version before coding each integration (CLAUDE.md rule) |
| Qdrant local file lock (CLI vs API concurrently) | Clear error message; documented; tests use `:memory:` |
| Windows specifics (paths, make shell, onnxruntime) | pathlib only; one-line make recipes; PowerShell commands in docs |
| Synthetic catalog too easy (everything trivially solved) | Deliberate one-char model collisions, variants, cross-brand near-duplicates, synonym-only descriptions |
| Hybrid/rerank doesn't beat baselines on some types | That's a valid result: report it and explain it (acceptance criterion 6), never adjust labels |

---

## 6. Resolved decisions (2026-11-20)
| Q | Decision | Where it lands |
|---|---|---|
| Q1 | Query prefix on/off ablation added (dev split only) | phase 7 |
| Q2 | BM25 drops docs sharing **no token** with the fully processed query (SKU/model parts + fuzzy-corrected brand). Score sign not used. Tests: single-product catalog, typo'd brand | phase 3; DECISIONS D-001 |
| Q3 | `COHERE_RERANK_MODEL=rerank-v5.0-pro`. New `COHERE_DOC_FORMAT=text\|yaml` ablation on dev (Cohere only; local reranker stays plain text) | phases 1, 6, 7; D-003, D-004 |
| Q4 | Cohere trial key is in `.env` (never read/printed by me). Disk cache + 20-call live budget | phase 6; D-005 |
| Q5 | Thin service functions for generate/index/eval/stats; `factory.py` the only constructor; CLAUDE.md updated | all phases; D-006 |
| Q6 | zero_result = n/a for bm25/dense/hybrid; thresholds tuned on dev per reranker, both recorded in EVALUATION.md | phase 7; D-007 |
| — | All ablations/tuning on dev only; test split run once with the final config for the mode comparison | phase 7; D-008 |

Phase 6 also covers: building the YAML doc text (via `pyyaml`, added in phase 1 because the
handwritten golden file also uses YAML). Phase 7 also covers: the Cohere text-vs-yaml ablation on
dev, cached on disk so it spends trial quota once.
