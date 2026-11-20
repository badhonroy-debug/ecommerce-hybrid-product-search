# Decisions

Each entry: context, decision, consequences. Library facts were checked against installed source,
not memory. Versions probed on 2026-11-19: fastembed 0.9.1, rank-bm25 0.2.2, cohere 7.3.1,
qdrant-client 1.20.0.

## D-001 BM25 candidate rule: token overlap, not score sign (2026-11-20)
**Context.** SPEC originally said "drop BM25 hits with score ≤ 0". `BM25Okapi._calc_idf` computes
idf = ln((N − df + 0.5)/(df + 0.5)) and replaces negative idf (df > N/2) with
`epsilon * average_idf` (epsilon = 0.25). Measured on a 10-doc corpus: df=8 → 0.347, df=5 → **0.0**,
df=4 → 0.368, df=1 → 1.846. In a 1-document corpus every idf is negative, the floor is negative too,
and every score is negative (−0.27). An empty corpus raises `ZeroDivisionError`.
**Decision.** A document is a BM25 candidate iff it shares at least one token with the fully
processed query token list (tokenized, SKU/model-number parts expanded, units normalized, plus the
fuzzy-corrected brand token). Score sign is ignored. The empty catalog is handled before BM25Okapi is
constructed.
**Consequences.** Single-product catalogs and df = N/2 terms behave sensibly. The IDF quirks are
pinned by a test against the installed version (phase 3). Ranking still uses BM25Okapi's scores, so
the non-monotonic IDF floor for very common terms stays and is noted in EVALUATION.md where relevant.

## D-002 Embedding query prefix added by our code (2026-11-20)
**Context.** For `BAAI/bge-small-en-v1.5`, fastembed uses `OnnxTextEmbedding`, whose `query_embed`
is the base implementation that just calls `embed()`: no instruction is added.
**Decision.** `EMBED_QUERY_PREFIX` defaults to "Represent this sentence for searching relevant
passages: " and is added by our embedder to queries only, exactly once. It is part of the query
cache key and the index manifest. "Prefix on/off" is a dev-split ablation.
Also: fastembed falls back to the system temp dir if `FASTEMBED_CACHE_PATH` is unset, so we
always pass `cache_dir` explicitly and fail at startup without it.

## D-003 Cohere model (2026-11-20)
**Decision.** `COHERE_RERANK_MODEL=rerank-v5.0-pro` (the installed SDK's docstring example; Cohere docs
list v5.0-pro/-fast as current). Call: `cohere.ClientV2(api_key, timeout).rerank(model, query,
documents, top_n, max_tokens_per_doc, request_options={"max_retries": 0})`; the result uses `.results[i].index` and
`.relevance_score`. SDK retries are disabled; our own exponential backoff on 429/5xx so retries are
testable and counted.

## D-004 Reranker document formats (2026-11-20)
**Decision.** Local cross-encoder: always the SPEC §10 plain-text format. Cohere: `COHERE_DOC_FORMAT`
= `text` (same plain text) or `yaml` (product fields serialized as YAML, Cohere's recommended format for
structured data). Default `text`; text vs yaml is a dev-split ablation, and the winner may become the
final config. YAML serialization uses `pyyaml`.

## D-005 Cohere quota protection (2026-11-20)
**Decision.** The trial key lives only in `.env` (gitignored, held as `SecretStr`, never logged).
Cohere results are cached on disk keyed by (model, doc format, query, filters, candidate ids), so
re-running eval spends no quota. `pytest -m live` enforces a hard budget of 20 calls recorded in a
gitignored file.

## D-006 Layering (2026-11-20)
**Decision.** `cli.py`/`api.py` import only `service.py`. `service.py` exposes search plus thin
`generate`, `index`, `evaluate`, `stats` functions and depends only on `interfaces.py` Protocols.
`shopsearch/factory.py` is the only module that constructs concrete retrievers, embedders,
rerankers and Qdrant clients. CLAUDE.md updated accordingly.

## D-007 zero_result scoring (2026-11-20)
**Decision.** zero_result queries are scored only in rerank modes: "correct" if the top hit's rerank
score is below a threshold. Thresholds are tuned on dev **separately** for the local cross-encoder
(unbounded logits) and Cohere (0–1). Both are recorded in EVALUATION.md. bm25/dense/hybrid report n/a.

## D-008 Split discipline (2026-11-20)
**Decision.** All ablations and parameter tuning (stemming, boosts, RRF_K, RERANK_CANDIDATES, query
prefix, Cohere doc format, zero_result thresholds) run on the dev split only. The test split is run
once with the final chosen configuration, for the mode comparison table (bm25, dense, hybrid,
hybrid_rerank local, hybrid_rerank Cohere). This is how I read "only the final chosen
configuration is reported on the test split": every mode on test uses the final parameters, and no
ablation variant appears on test.

## D-009 Small additions to SPEC §3 (2026-11-20)
`BM25_STEMMING` (default false; in-house suffix stripper, no nltk) and `COHERE_DOC_FORMAT`
(default text) were added to the settings list. Phase 1 also added `GOLDEN_HANDWRITTEN_PATH`
(default `./data/golden_handwritten.yaml`, the hand-written query + label-rule source from PLAN §2.3).
A test keeps `.env.example` and `Settings` in sync.

## D-011 Synthetic catalog design (phase 2, 2026-11-20)
- Built from **model families**: brand + subcategory + model number + fixed attributes + price +
  one shared description, emitted as 1-4 variants (color, or size for apparel/shoes/bed frames).
  25% of families get a sibling whose model number differs in its last digit (MX-400 / MX-401),
  15% get a cross-brand near-duplicate (same attributes, similar price, new model number).
- Three model-number styles: `MX-400` codes (electronics, computer accessories, some sports),
  `Pro 3S` (electronics, kitchen), and line names `Summit 12` (everything else). Line names
  also collide one-character-apart by chance, which is realistic and adds more exact-match stress.
- Synonyms (couch, earphones, notebook stand, ...) never appear in titles or tags. Each family's
  description uses the canonical noun or a random synonym with probability 0.5, so BM25 can match
  a synonym query on some products' descriptions but not on titles. Measured, not hidden.
- Monitor/desk sizes appear in titles as `27-inch`, `27"` or `27 inch` (random per product) to
  stress unit normalization (SPEC §6).
- Output is UTF-8 JSONL with LF endings, written as bytes, so the SHA-256 is identical on every
  OS. A test regenerates the default catalog and compares it byte-for-byte with `data/`.

## D-012 Golden set construction (phase 2, 2026-11-20)
- 104 queries: 55 generated, 49 hand-written; every type has 11 except semantic (16).
- Hand-written queries are **label rules** in `data/golden_handwritten.yaml`
  (`{grade, where}` over product fields / attributes, `__gte`/`__lte`, any-of lists); the generator
  materializes product ids. A product's grade is its best matching rule. Products failing the
  query's request filters are never relevant. Rule matching is type-strict (YAML `32` != `"32"`,
  `true` != `1`).
- Queries whose rules match nothing (only possible with non-default size/seed) are **skipped and
  reported**, never silently relabelled. A test asserts zero skips on the committed default data.
- Generated `partial_model` queries prefer models that have a one-character-apart sibling and
  rotate across the three model-number styles, so SKU-like codes (`eh-760 mouse`) are represented.
- Generated queries are built from structured fields (model number, attribute phrases, synonyms,
  typos); a test asserts no query contains any full product title.
- dev/test split: stratified by query_type, seeded (`golden:<seed>`), dev gets the extra one when
  a type has an odd count.
- Known property: `h-attribute-01` ("waterproof running jacket size M") has **no grade-2 product**
  in the seed-42 catalog (no waterproof running jacket comes in M); its 6 grade-1 labels are the
  other sizes. Kept as-is: it's a realistic "exact item unavailable" query.

## D-010 Phase 1 scaffolding choices (2026-11-20)
- Package at repo root (`shopsearch/`, SPEC §2), built with `uv_build` (`module-root = ""`).
- Logging module is `shopsearch/log.py`, not `logging.py`, to avoid confusion with the stdlib name.
- `FASTEMBED_CACHE_PATH` is required and **rejected if it's inside the system temp dir**. pytest's
  default `tmp_path` lives in the system temp dir, so pytest runs with `--basetemp=.pytest_tmp`
  (gitignored, in-repo) rather than weakening the check.
- Tests are hermetic: an autouse fixture blocks non-localhost sockets/DNS (exempt: `model`, `live`
  markers) and another removes all ShopSearch env vars and runs each test in a temp cwd, so the
  real `.env` and API key are never read by the default test run.
- All runtime deps (incl. fastapi/uvicorn for phase 8) were added now so the lockfile is pinned
  once. Locked: cohere 7.3.2 (probe used 7.3.1; `ClientV2.rerank` signature re-verified unchanged),
  fastembed 0.9.1, rank-bm25 0.2.2, qdrant-client 1.20.0, rapidfuzz 3.14.6. No torch or
  sentence-transformers in the environment.
