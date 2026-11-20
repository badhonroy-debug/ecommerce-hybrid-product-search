# Progress

Plan: see PLAN.md. Each phase ends with `make lint test`, a PROGRESS update, and a commit `phase N: <summary>`.

- [x] Phase 0 — Planning: PLAN.md written, library facts verified, approved 2026-11-20 (Q1–Q6 resolved → docs/DECISIONS.md)
- [x] Phase 1 — Scaffold (uv project, config, errors, models, interfaces, Makefile, lint/type/test setup)
- [ ] Phase 2 — Generator + loader + golden queries (determinism + validation tests)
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

## Deviations
- `shopsearch/log.py` instead of `logging.py` (D-010).
- Added setting `GOLDEN_HANDWRITTEN_PATH` (D-009).
- pytest runs with `--basetemp=.pytest_tmp` so the "cache not in system temp" rule can stay strict (D-010).

## Open issues
- `.env` is not in the project folder yet (checked only that it exists, never read it). Before
  phase 4 (real models) and phase 6 (Cohere) it needs `FASTEMBED_CACHE_PATH=D:\dev-cache\fastembed`
  and `COHERE_API_KEY=...`. `Copy-Item .env.example .env` and fill those two in.
- The scratch venv used for the phase-0 probes lives in my session scratchpad; it is not part of the project.
