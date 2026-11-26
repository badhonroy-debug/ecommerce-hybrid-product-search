# Progress

Plan: see PLAN.md. Each phase ends with `make lint test`, a PROGRESS update, and a commit `phase N: <summary>`.

- [x] Phase 0 — Planning: PLAN.md written, library facts verified, approved 2026-11-20 (Q1–Q6 resolved → docs/DECISIONS.md)
- [x] Phase 1 — Scaffold (uv project, config, errors, models, interfaces, Makefile, lint/type/test setup)
- [x] Phase 2 — Generator + loader + golden queries (determinism + validation tests) — **awaiting your review of `data/golden_handwritten.yaml`**
- [x] Phase 3 — Tokenizer + query analyzer + BM25 retriever + `index` / `search --mode bm25`
- [x] Phase 4 — Dense retriever (fastembed + Qdrant local) + `--mode dense`
- [x] Phase 5 — Fusion (rrf, weighted_rrf, convex) + `--mode hybrid` + `--explain` + `compare`
- [x] Phase 6 — Rerankers (local, Cohere, noop, fallback) + `--mode hybrid_rerank`
- [x] Phase 7 — Evaluation + ablations + docs/EVALUATION.md + docs/DECISIONS.md + README
- [x] Phase 8 — FastAPI layer + demo page at `/ui` (scope added 2026-11-20, D-020)
- [ ] Phase 9 — (Optional) Framework parity: LangChain, LlamaIndex
- [x] Phase 10 — Week-3 review fixes (LLM query expansion, abstention, shipped eval rows,
  query-text filters, probe set)

## Phase 1 — done (2026-11-20)
- git repo (`main`), uv project on Python 3.12.11, all runtime + dev deps locked in `uv.lock`.
- `config.py` (every SPEC §3 setting, fail-fast `ConfigError` naming each bad env var, cache path
  required and not in system temp, API key as `SecretStr` and masked in repr), `errors.py`
  (18 UPPER_SNAKE codes, user → exit 1 / system → exit 2), `models.py`, `interfaces.py`
  (Embedder, LexicalRetriever, DenseRetriever, Reranker Protocols + `Candidate`), `log.py`,
  `cli.py` (`--help`, `--version`, error → exit-code mapping, no tracebacks).
- Makefile (`lint`, `test`, `test-model`, `test-live`, `format`), `.env.example`, `.gitignore`,
  README setup section, docs skeletons.
- Tests: 51 passing offline (config defaults/validation/env file/secret masking/.env.example sync,
  error codes, model validation, CLI exit codes, network guard blocks connect + DNS + urllib and
  allows localhost, FakeEmbedder protocol conformance).
- `make lint test`: ruff check + format check + mypy strict: clean; 51 passed.

## Phase 2 — done (2026-11-20)
- `shopsearch/data/vocab.py` (20 fictional brands, 7 categories, 35 subcategories with attribute
  schemas, synonyms, description templates), `generator.py` (seeded model families with variants,
  one-char-apart siblings, cross-brand near-duplicates), `labels.py` (label rules → labels),
  `golden.py` (generated queries, hand-written YAML loader, stratified split), `loader.py`
  (validated JSONL load with one aggregated report; deterministic writer),
  `retrieval/filters.py` (product filter predicate), `service.generate_data`, CLI `generate`.
- `data/catalog.jsonl` (1,500 products, sha256 015e91cc…) and `data/golden_queries.jsonl`
  (104 queries: 56 dev / 48 test, 0 skipped) committed; `data/golden_handwritten.yaml` (49 queries).
- Tests: 109 passing (58 new): byte-identical regeneration, committed files == regeneration,
  exact sizes 0/1/2/7/200, SKU format/codes, 2-4 sentence descriptions, sibling models, variants,
  near-duplicates, inch formats, synonyms absent from titles/tags, loader aggregated errors
  (dup id/sku, bad price/rating, missing field, bad JSON, truncation), golden balance/split/labels/
  no-title-copy, per-type label checks, small-catalog skipping, label-rule semantics, typo maker.
- `make lint test`: ruff + format + mypy strict clean; 109 passed.

## Phase 2 review — golden validator (2026-11-20)
- `shopsearch golden check [--issues-only]` + `service.check_golden_set` + `data/golden_check.py`.
- Tokenizer/normalizer built early for the synonym-term counts (D-015).
- Held-out query synonyms; generated synonym queries use them only (D-013).
- YAML: new header, `split` on every entry, h-semantic-01 grade-1 rule removed, h-typo-03 →
  spelling_variant, h-typo-04..07 added, h-zero-06..10 → zero_result_hard (D-014).
- partial_model covers `QA-630` / `tr675` / `xq 320` / `om-730` spellings; 12 queries.
- Data regenerated: 1,500 products, 109 queries (58 dev / 51 test), 0 skipped.
- `make lint test`: clean; 148 passed. `golden check`: 1 error, 4 warnings, 17 info (exit 1).

## Deviations
- Phase 8: error schema adds a nullable `hint`; extra endpoints `/compare` and `/evaluation` for the
  demo page; searches serialized with a lock; startup failures keep the app up in 503 mode (D-024).
- Phase 7: evaluation-only settings (Cohere throttle 9 rpm + 5×5 s-base backoff, service rerank
  timeout 900 s) and memoized local reranking (D-023); `eval --report` and `--cohere-rpm` options
  added to the SPEC §13 CLI.
- Phase 6: Cohere cache key = (model, doc format, query, exact document texts) instead of
  (query, filters, candidate ids) (D-022); new setting COHERE_CACHE_PATH; new SearchResult.reranker
  field; a missing Cohere key is a user error, not a silent fallback.
- Phase 4: payload indexes are created but have no effect in local Qdrant (D-019); dense mode
  embeds the query without fuzzy brand corrections; index manifest is now v2 (per-part).
- Phase 3: SKU added to BM25 document text (D-018; consistent with SPEC §6's SKU token rule);
  `stats` deferred; manifest also stores `bm25_document_version`.
- `shopsearch/log.py` instead of `logging.py` (D-010).
- Added setting `GOLDEN_HANDWRITTEN_PATH` (D-009).
- pytest runs with `--basetemp=.pytest_tmp` so the "cache not in system temp" rule can stay strict (D-010).
- Phase 2: added `shopsearch/data/vocab.py`, `labels.py`, `golden.py` (not in SPEC §2's list; they
  split generator.py's responsibilities) and created `retrieval/filters.py` early for the shared
  filter predicate (D-011, D-012).

## Golden set frozen (2026-11-20): tag `golden-v1`
- 121 queries (63 dev / 58 test), every type ≥ 4 test; `golden check` 0 errors / 0 warnings.
- `data/golden_handwritten.yaml`, `data/golden_queries.jsonl`, `data/catalog.jsonl` are read-only,
  pinned by sha256 in `tests/integration/test_golden_frozen.py` (D-017).

## Phase 3 — done (2026-11-20)
- `text/query_analyzer.py` (validation, exact-SKU detection, fuzzy brand correction),
  `retrieval/filters.py` (validation with suggestions), `retrieval/bm25_retriever.py` (boosted docs,
  token-overlap candidates, filter-before-rank, JSON corpus), `indexing.py` (manifest, skip/rebuild,
  stale-index errors), `factory.py`, `SearchService` (bm25 mode + exact-SKU fast path), CLI `index`
  and `search` (`--mode/--reranker/--brand/--category/--min-price/--max-price/--in-stock/--min-rating/
  --top-k/--explain/--json`).
- Real run: `index` → 1,500 products, 5,027 BM25 terms, 0.08 s; second `index` skips. Searches
  verified by hand: model numbers (`eh 760`, `tr675`, `xq 320`) rank their model first with
  one-char siblings next; `nordwav` → "showing results for nordwave"; exact SKU (any case) fast
  path; missing SKU → same brand/category; filters respected; `couch` → 0 results (expected: a
  held-out synonym, which dense search should solve).
- Tests: 234 passing (+77): rank_bm25 IDF pinned (floor, df = N/2 → 0, single-doc negative,
  empty → ZeroDivisionError); single-product catalog; typo'd brand via corrected token; filters
  mask before top-k; every filter in retriever, service and on a real on-disk index; boosts change
  ranking; analyzer validation/SKU/fuzzy; index skip/rebuild/mismatch/version; CLI index/search/json/
  explain/no-results/friendly errors; all 11 frozen exact_sku golden queries hit@1 with zero
  retrieval calls (acceptance criterion 2).
- `make lint test`: ruff + format + mypy strict clean; 234 passed. `golden check`: 0 errors.

## Phase 4 — done (2026-11-20)
- `retrieval/embedder.py` (FastEmbedEmbedder: lazy model, explicit cache_dir, prefix-once;
  CachedEmbedder LRU 1000), `retrieval/dense_retriever.py` (embed text, Qdrant collection +
  payload, filter builder, retriever), `indexing.py` manifest v2 with per-part sections,
  `factory.py` (embedder, Qdrant client, `run_index`), `SearchService` dense mode + `close()`,
  CLI `index` reports both parts, `--explain` shows dense rank.
- Real run: `make test-model` 5 passed (downloaded bge-small-en-v1.5 into
  D:\techjays\AI-Engineering\dev-cache\fastembed; nothing in the system temp dir). Real `index`:
  1,500 × 384 vectors, about 77 s; the second run skips both parts.
- Observed (hand-run, not evaluation): dense finds sofas for "couch" (BM25: 0 results) and
  ergonomic mice for "comfortable mouse for long work days"; dense ranks the one-char sibling
  TR-670 above TR-675 for "tr675 smartwatches" (BM25 ranks TR-675 first); dense returns coffee
  makers, not insulated travel mugs, for "something to keep coffee hot all morning".
- Tests: 269 default (+35) + 5 model. Embedder (prefix once, lazy, normalized, errors, LRU),
  Qdrant (round trip, every filter equals the Python predicate, rewrite), indexing (parts
  rebuild independently, vanished collection, model/dim change), service dense (ranks, latency,
  cache, SKU/stopword never embed, close), CLI on-disk pipeline in both modes with filters.
- `make lint test`: ruff + format + mypy strict clean; 269 passed. `make test-model`: 5 passed.

## Phase 5 — done (2026-11-20)
- `retrieval/fusion.py` (rrf, weighted_rrf, convex with all-equal guard, deterministic ties),
  `SearchService` hybrid mode (both retrievers, same filters, fusion stage latency, one-sided
  notices) and `compare()`, CLI `--explain` (per-list ranks, contributions, fused rank) and
  `compare QUERY [--top-k]`.
- Real run: acceptance-criterion-1 command `compare "comfortable mouse for long work days"`
  works on the real indexes (hybrid_rerank column says "arrives in phase 6"). Hybrid fixes
  "tr675" (exact model #1); "couch" is carried by dense alone (BM25 contributes 0); a typo'd
  brand gets contributions from both lists.
- Tests: 297 default (+28): hand-computed RRF / weighted RRF / convex values, both tie-break rules,
  all-equal and single-item normalization, alpha extremes, the convex-vs-RRF outlier case,
  duplicates appearing once, contributions adding up to the score, empty inputs; service hybrid
  (ranks, the RRF formula against reported ranks, one-sided notice, every method, filters, SKU fast
  path never embeds, compare columns); on-disk CLI pipeline in bm25/dense/hybrid with every
  filter, the explain columns, and compare.
- `make lint test`: ruff + format + mypy strict clean; 297 passed.

## Phase 6 — done (2026-11-20)
- `retrieval/rerankers.py` (rerank text/YAML formats, Noop, LocalCrossEncoderReranker with lazy
  model, CohereReranker with retries/backoff/disk cache), `SearchService` hybrid_rerank (top
  RERANK_CANDIDATES only, worker-thread time limit, fallback to fused order with reason + notice,
  rerank score / rank change in Explanation), `factory.build_rerankers`, CLI explain columns
  "rerank score / rank change", footer "reranked by …", compare column live. New setting
  `COHERE_CACHE_PATH`; `SearchResult.reranker`.
- Real runs: `make test-model` 6 passed (MiniLM downloaded into the configured cache);
  `make test-live` 1 passed (one real Cohere call; mug ranked first; repeat served from cache;
  budget 1/20). Acceptance criterion 1 `compare` now shows all four columns. Coffee query:
  rerankers can't fix it because no insulated mug reaches the top-25 candidates (D-022).
- Tests: 331 default (+34) + 6 model + 1 live. Formats/truncation, Noop order, local lazy load
  and error wrapping, Cohere result mapping, 429→429→success with backoff, 5xx exhausted, timeout
  retried, 401 not retried, retryability table, in-memory + on-disk cache, cache-key parts, YAML
  docs, factory with/without key; service: only the top-N sent, reorder + explain, tail keeps
  fused order, none provider, per-request override, exception / timeout / load-failure / Cohere
  timeouts → fused order, Cohere 429 then success, missing key → exit-1 error, SKU never
  reranks, filters respected.
- `make lint test`: ruff + format + mypy strict clean; 331 passed.

## Phase 7 — done (2026-11-20)
- `evaluation/metrics.py` (Hit/MRR/graded NDCG/Recall, percentiles), `evaluation/run_eval.py`
  (runs, zero-result threshold tuning, one-knob-at-a-time selection, dev/test orchestration),
  `evaluation/results.py` (JSON + frozen final_config with sha guards), `evaluation/report.py`
  (generated tables between markers), `factory.EvalWorkbench` (shared components, BM25 re-tokenized
  per config, memoized local reranker, throttled Cohere), `service.run_evaluation`, CLI
  `eval [--split dev|test] [--compare] [--reranker] [--cohere-rpm] [--report]`. Cohere reranker
  gained a throttle and configurable backoff; SearchService gained `owns_components`.
- Real runs: dev with ablations (152 Cohere calls, 0 fallbacks) → final config `convex +
  stemming`; test once (53 Cohere calls, 0 fallbacks). docs/EVALUATION.md (generated tables +
  hand-written analysis) and README findings written.
- **Test result:** NDCG@10 bm25 0.771 · dense 0.855 · hybrid RRF 0.866 · convex 0.852 · + local
  rerank 0.896 · + Cohere rerank **0.925** (Hit@1 0.980). The dev-chosen convex fusion reversed on
  test; reported honestly, config unchanged (D-023).
- Tests: 350 default (+19): metrics with hand-computed values; runner records, the exact-SKU
  "not a fallback" rule, per-type and latency aggregation; threshold tuning; selection rule;
  test-run overrides; final-config guards; JSON + report rendering preserving hand-written text.
  A test caught a fallback-count bug before any results were used (D-023).
- `make lint test`: ruff + format + mypy strict clean; 350 passed.

## Phase 8 — done (2026-11-20)
- `shopsearch/api.py` (lifespan loading + warm-up, startup-failure 503 mode, request-id middleware,
  one error schema, lock-serialized search; `/search`, `/compare`, `/products/{id}`, `/health`,
  `/stats`, `/evaluation`, `/ui`), `shopsearch/web/index.html` (demo page), `SearchService.warm_up /
  health / stats`, `service.index_manifest / evaluation_summary`, CLI `stats`. API/demo use RRF
  (the settings default; D-024).
- Real run: `uvicorn shopsearch.api:app` on the real indexes. `/health` ok with the embedder,
  local and Cohere rerankers loaded at startup; default `/search` reranked by local in ~0.8 s;
  `/compare "couch"` shows bm25 = no results vs dense/hybrid/rerank = sofas; `/products`, `/stats`
  (fusion rrf), `/evaluation`, `/ui` (21 KB, text/html) all 200; errors 400/422/404 in the schema
  with the request id echoed; `--reranker cohere` via the API works (1 real call; 217 total).
  The page's JavaScript passes `node --check`. It has **not** been clicked through in a browser
  by me: please open http://127.0.0.1:8000/ui.
- Tests: 378 default (+28): lifespan loads once, health, startup failure → 503 schema, every mode,
  every filter in every mode through HTTP, exact SKU and corrections, 9 error cases (status + code
  + schema + request id), hint text, request-id echo, internal errors hide details, products,
  stats, compare, evaluation (missing / present), page self-contained (no external URLs, no
  innerHTML, only existing endpoints).
- `make lint test`: ruff + format + mypy strict clean; 378 passed.

## Phase 10 — done (2026-11-26): week-3 review fixes
Source: the team lead's review "What can go wrong in advanced retrieval" (4 issues). Decisions
from you: allow an LLM for query expansion; flag weak matches; post-hoc shipped rows; a separate
probe set. Recorded as D-025 … D-029; SPEC §0/§3/§7/§7a/§10/§12–§15/§18 and CLAUDE.md updated.
- **Issue 1, recall / query transformation (D-025):** optional Claude query expansion
  (`--expand multi_query|hyde|both`, API `expand=`, `QUERY_EXPANSION`), `anthropic` 2.14.0 added
  with `uv add`. One cached call per query; multi-list RRF (`rrf_lists`); never for SKUs or queries
  with digits; failures fall back with a notice. Dev study command `eval --split dev --expansion`
  with an identifier guard. Model `claude-sonnet-5-5` (enough for short rewrites; cheaper and
  faster than Opus). Dev (48 calls): **chose `multi_query`**, hybrid_rrf 0.890 → 0.918 (hyde
  0.917, both 0.914), identifier types unchanged. Test post-hoc (42 calls): hybrid_rrf 0.863 →
  0.934, Recall@50 0.909 → 0.949, semantic 0.645 → 0.946; + Cohere 0.954; + local 0.920 (MiniLM
  lowers the expanded ranking). Uncached cost ≈ 2.5 s p50. Default stays `off`.
- **Issue 2, abstention (D-026):** the service applies the dev thresholds: `weak_match` + notice
  (`ABSTAIN_MODE=flag`, default), `hide`, or `off`. CLI "No strong match", API field, page banner.
  Real check: "zzqx flurb" → flagged (top score −5.9 vs threshold −1.56).
- **Issue 3, eval vs shipped (D-029):** `eval --split test --config shipped` written to
  `docs/eval/test_shipped_default.json` (post-hoc, 42 Cohere calls). Every table has a config
  column and a 95% bootstrap CI; paired-bootstrap difference tables; README headline table is now
  the shipped config. Shipped: RRF 0.863, + local 0.901, + Cohere 0.926 NDCG@10.
- **Issue 4, constraints / negation (D-027, D-028):** price/stock phrases in the query text become
  filters (`PARSE_QUERY_FILTERS`); real check: "wireless keyboard under 50" → price ≤ $50, all hits
  ≤ $50. Negation is not handled in code; measured by the probe set.
- **Probe set (D-028):** `data/probe_queries.yaml`, 42 probes (30 zero-result, 15 hard; 6
  negation; 6 price), validated by `shopsearch golden probes` (0 errors). Results (40 Cohere +
  40 Claude calls): price NDCG 1.000 with the parser vs 0.499 without (top-5 within price 100% vs
  47%); zero-result probes flagged 83% local / 90% Cohere (hard look-alikes 67% / 80%); answerable
  probes wrongly flagged 8% / 0%; negation NDCG 0.330 local, 0.552 Cohere, 0.500 local + expansion.
- Demo page: expansion selector, weak-match banner, "also searched for", shipped rows with config
  and CI in the Evaluation tab.
- Tests: 464 default (+86): query-text filters (incl. 9 non-price numbers), expander request
  shape / cache / every failure type (fake client), multi-list RRF, service expansion /
  abstention / filters, eval study + probes + CIs + report, API, CLI; plus 1 live Claude test.
- Deviation: the test split was looked at again (post-hoc shipped rows). It is labelled, and
  nothing was selected from it (D-029).

## Open issues
- Local reranking costs ≈ 580 ms p50 per query for 25 candidates on this CPU (D-022, EVALUATION §6).
- The demo page needs a manual click-through in a browser (not automated here).
- Negation is still weak (probe NDCG 0.28–0.55); abstention misses 20–33% of look-alike nonsense
  queries. Both are documented limitations (EVALUATION §8).
- With expansion on, the local MiniLM reranker lowers NDCG (0.934 → 0.920 on test); a candidate
  for a later change (e.g. skip local rerank when expanding), not tuned here.
- Known BM25 artifact: the brand code `OAK` collides with the material "oak" because SKUs are
  indexed (D-018). Mild; measurable in phase 7.
- `stats` command deferred to the API phase (D-018).
- `.env` resolved: `FASTEMBED_CACHE_PATH=D:\techjays\AI-Engineering\dev-cache\fastembed` loads
  (verified 2026-11-20; folder is created on first model download in phase 4). `COHERE_API_KEY` present.
- The scratch venv used for the phase-0 probes lives in my session scratchpad; it is not part of the project.
