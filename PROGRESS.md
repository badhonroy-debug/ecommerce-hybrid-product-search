# Progress

Plan: see PLAN.md. Each phase ends with `make lint test`, a PROGRESS update, and a commit `phase N: <summary>`.

- [x] Phase 0 — Planning: PLAN.md written, library facts verified, approved 2026-11-20 (Q1–Q6 resolved → docs/DECISIONS.md)
- [x] Phase 1 — Scaffold (uv project, config, errors, models, interfaces, Makefile, lint/type/test setup)
- [x] Phase 2 — Generator + loader + golden queries (determinism + validation tests) — **awaiting your review of `data/golden_handwritten.yaml`**
- [ ] Phase 3 — Tokenizer + query analyzer + BM25 retriever + `index` / `search --mode bm25`
- [ ] Phase 4 — Dense retriever (fastembed + Qdrant local) + `--mode dense`
- [ ] Phase 5 — Fusion (rrf, weighted_rrf, convex) + `--mode hybrid` + `--explain` + `compare`
- [ ] Phase 6 — Rerankers (local, Cohere, noop, fallback) + `--mode hybrid_rerank`
- [ ] Phase 7 — Evaluation + ablations + docs/EVALUATION.md + docs/DECISIONS.md + README
- [ ] Phase 8 — FastAPI layer
- [ ] Phase 9 — (Optional) Framework parity: LangChain, LlamaIndex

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

## Open issues
_None._ Next: phase 3 (BM25 retriever, `index`, `search --mode bm25`). The tokenizer is already
built (D-015).
- **`.env`: `FASTEMBED_CACHE_PATH=` is empty** (checked key presence only, never values). Phase 2 ran
  with it set for the process only. Please set `FASTEMBED_CACHE_PATH=D:\dev-cache\fastembed` in
  `.env` before phase 4. `COHERE_API_KEY` is present.
- The scratch venv used for the phase-0 probes lives in my session scratchpad; it is not part of the project.
