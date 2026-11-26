# ShopSearch — E-Commerce Hybrid Product Search (POC Specification)

## 0. Requirement (source of truth)
"Combine BM25 SKU/brand search with dense vector semantic search, fused via RRF and
reranked with Cohere Rerank."
Learning goal: show, with measured numbers, when BM25 wins, when dense search wins, how
RRF fusion combines them, and how much reranking adds. Every feature serves that goal.
This project used NO LLM and made NO Anthropic API calls through phase 8. Amended
2026-11-26 after the week-3 retrieval review (docs/DECISIONS.md D-025): ONE optional use of the
Claude API is allowed, query expansion (§7a). It is off by default, needs ANTHROPIC_API_KEY,
is cached on disk, and never runs in the default test suite. Nothing else may call an LLM.

## 1. Tech stack
- Python 3.12, `uv`, all versions pinned in the lockfile.
- `rank_bm25` (BM25Okapi) for lexical search.
- `fastembed` for dense embeddings: `BAAI/bge-small-en-v1.5` (384 dims), CPU, ONNX.
  No torch, no sentence-transformers.
- `fastembed` TextCrossEncoder for the local reranker (default). Candidate models:
  `Xenova/ms-marco-MiniLM-L-6-v2` (small, default) and `BAAI/bge-reranker-base`
  (larger, better, optional). Verify exact names with
  `TextCrossEncoder.list_supported_models()` before using them.
- `anthropic` SDK for the optional LLM query expansion (§7a; off by default).
- `cohere` SDK for Cohere Rerank (optional; works with a free trial key).
  The rerank model name comes from config; verify the current model name in the
  installed SDK/docs before using it.
- `qdrant-client` in LOCAL mode (`QdrantClient(path=...)`), no server, no Docker.
  Tests use `QdrantClient(":memory:")`.
- `rapidfuzz` for typo-tolerant brand/category matching.
- Typer + Rich (CLI), FastAPI + Pydantic v2 (API, last phase), pydantic-settings.
- pytest, ruff, mypy (strict on `shopsearch/`).
- Optional dependency group `frameworks`: `langchain-community`, `llama-index-core`
  (only for the parity phase, §11).

## 2. Project layout
shopsearch/
  config.py              # pydantic-settings; every tunable lives here
  models.py              # Product, SearchRequest, SearchFilters, SearchHit, SearchResult, Explanation
  errors.py              # AppError subclasses with UPPER_SNAKE codes
  interfaces.py          # Protocols: LexicalRetriever, DenseRetriever, Reranker, Embedder
  data/
    generator.py         # deterministic synthetic catalog + golden queries
    loader.py            # load/validate catalog JSONL
  text/
    tokenizer.py         # SKU/model-number-aware tokenizer for BM25
    normalize.py         # units, casing, whitespace, synonyms
    query_analyzer.py    # detects SKU patterns, brands, filters in query text
  retrieval/
    bm25_retriever.py    # rank_bm25 wrapper with filtering
    dense_retriever.py   # fastembed + qdrant
    fusion.py            # RRF, weighted RRF, min-max convex combination
    rerankers.py         # LocalCrossEncoderReranker, CohereReranker, NoopReranker
  indexing.py            # builds both indexes, writes index manifest
  factory.py             # the ONLY module that constructs concrete retrievers/embedders/rerankers
  service.py             # search orchestration + thin generate/index/eval/stats functions;
                         # the only module cli.py and api.py call
  evaluation/
    metrics.py           # hit@k, MRR@k, NDCG@k, recall@k
    run_eval.py          # compare modes/configs, per-query-type breakdown
  cli.py
  api.py
  web/index.html         # demo page served at /ui (phase 8); talks to the API only
data/                    # catalog.jsonl, golden_queries.jsonl (generated, committed)
indexes/                 # qdrant local folder + bm25 corpus (gitignored)
tests/unit/, tests/integration/, tests/fakes.py
docs/DECISIONS.md, docs/EVALUATION.md
Makefile, .env.example, README.md, PROGRESS.md

## 3. Configuration (.env.example lists all, with defaults)
CATALOG_PATH=./data/catalog.jsonl, GOLDEN_PATH=./data/golden_queries.jsonl,
INDEX_DIR=./indexes, CATALOG_SIZE=1500, CATALOG_SEED=42,
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5, EMBEDDING_DIM=384,
EMBED_QUERY_PREFIX="Represent this sentence for searching relevant passages: " (verified:
fastembed 0.9.1 query_embed adds NO instruction for bge-small-en-v1.5, so our code adds it to
queries only, exactly once; documents never get a prefix), EMBED_BATCH_SIZE=64,
FASTEMBED_CACHE_PATH (must be set; never default to the system temp dir),
BM25_K1=1.5, BM25_B=0.75, BM25_TITLE_BOOST=2, BM25_BRAND_BOOST=2,
CANDIDATES_PER_RETRIEVER=50, RRF_K=60, RRF_WEIGHT_BM25=1.0, RRF_WEIGHT_DENSE=1.0,
FUSION_METHOD=rrf|weighted_rrf|convex, CONVEX_ALPHA=0.5,
RERANK_PROVIDER=local|cohere|none (default local), RERANK_CANDIDATES=25,
LOCAL_RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2, COHERE_API_KEY (optional),
COHERE_RERANK_MODEL=rerank-v5.0-pro, COHERE_DOC_FORMAT=text|yaml (default text),
BM25_STEMMING=false, RERANK_TIMEOUT_S=10, RERANK_MAX_DOC_TOKENS=256,
TOP_K=10, MAX_TOP_K=50, MAX_QUERY_CHARS=200, FUZZY_BRAND_THRESHOLD=85,
LOG_LEVEL, LOG_FORMAT=json|console.
Added after the week-3 review: PROBES_PATH=./data/probe_queries.yaml,
ABSTAIN_MODE=flag|hide|off (default flag), ABSTAIN_THRESHOLD_LOCAL / ABSTAIN_THRESHOLD_COHERE
(defaults = the dev-tuned thresholds in docs/eval/final_config.json),
PARSE_QUERY_FILTERS=true, QUERY_EXPANSION=off|multi_query|hyde|both (default off),
ANTHROPIC_API_KEY (optional), QUERY_EXPANSION_MODEL=claude-sonnet-5-5, QUERY_EXPANSION_N=3,
QUERY_EXPANSION_TIMEOUT_S=30, QUERY_EXPANSION_CACHE_PATH=./.cache/query_expansion.jsonl.
Fail at startup with a clear message for invalid or missing settings.

## 4. Synthetic catalog (deterministic, seeded)
- `shopsearch generate` writes `data/catalog.jsonl` (CATALOG_SIZE products) and
  `data/golden_queries.jsonl`. Same seed -> byte-identical output.
- Product fields: product_id, sku, title, brand, category, subcategory, price (2 decimals,
  > 0), currency, rating (1.0–5.0), review_count, in_stock, attributes (dict: color, size,
  material, wattage, capacity, etc. per category), description (2–4 sentences), tags.
- Use FICTIONAL brand names (15–25 brands), 6–8 categories (e.g. electronics, computer
  accessories, home & kitchen, furniture, apparel, sports, beauty), several
  subcategories each.
- SKUs follow a realistic pattern such as `BRD-CAT-12345` plus model numbers in titles
  like "MX-400", "Pro 3S", "27-inch". Include products whose model numbers differ by one
  character, to stress exact matching.
- Include product variants (same model in several colors/sizes) and near-duplicates
  across brands, so reranking has real work to do.
- Descriptions are built from varied templates and a synonym pool (sofa/settee,
  headphones/headset) so semantic queries don't just repeat title words.
- Held-out query synonyms (couch, earphones, notebook stand, bookcase, sneakers, jogging,
  sunblock, ...) NEVER appear in the catalog text of the subcategory they refer to, so synonym
  queries can only be answered semantically (docs/DECISIONS.md D-013).
- Validate on load with Pydantic; reject the file with a clear report on duplicate
  product_id or sku, missing fields, invalid prices or ratings.

## 5. Golden query set (written before retrieval is built)
- Each line: query_id, query, query_type, filters (optional), relevant
  {product_id: grade} with grade 2 = exact/ideal, 1 = acceptable, split = dev|test.
- At least 80 queries, balanced across types:
  exact_sku ("BRD-ELE-10442"), partial_model ("mx-400 mouse"), brand_category
  ("Nordwave headphones"), semantic ("something to keep coffee hot all morning"),
  attribute ("waterproof running jacket size M"), filtered ("wireless keyboard under 50"),
  typo ("nordwav headphnes"), spelling_variant ("moisturiser"), synonym ("couch" when
  catalog says sofa), zero_result (things not in the catalog, expected empty or
  low-confidence), zero_result_hard (not in the catalog but sharing words with it, e.g.
  "garden hose reel"); zero_result_hard is reported separately.
- About half generated from catalog data, about half written by hand as paraphrases.
  Generated queries must not copy title strings verbatim (that would unfairly favor BM25).
- Hand-written queries (data/golden_handwritten.yaml) carry their own split, assigned once
  (stratified per type, seeded) and frozen. `shopsearch golden check` validates the whole set
  against the catalog before any evaluation (exit 1 on errors).
- Tune parameters on the dev split only; report final numbers on the test split.

## 6. Text processing for BM25
- Tokenizer rules (unit-tested):
  lowercase; keep SKU-like and model-number tokens whole AND emit their parts
  ("BRD-ELE-10442" -> "brd-ele-10442", "brd", "ele", "10442"; "MX-400" -> "mx-400",
  "mx", "400", "mx400"); normalize units ("27 inch", "27-inch", 27" -> "27in");
  remove a small English stopword list but never remove tokens containing digits;
  optional light stemming for alphabetic words only (config flag, default off;
  compare it in eval).
- rank_bm25 has no field weights, so build each document's token list as:
  title tokens x BM25_TITLE_BOOST + brand tokens x BM25_BRAND_BOOST + category,
  subcategory, attribute values, tags, description tokens. Document this in DECISIONS.md.
- Note in DECISIONS.md: BM25Okapi can produce negative/floored IDF for very common terms
  in small corpora (its epsilon handling); verify behavior in the installed version
  with a test.
- Persist the tokenized corpus as JSON in INDEX_DIR and rebuild BM25Okapi at startup
  (fast at this size). Do not use pickle.

## 7. Query analysis (cheap, before any model call)
- Validate: strip control chars, collapse whitespace, reject empty, over MAX_QUERY_CHARS,
  or punctuation-only queries with specific messages.
- Exact SKU fast path: if the whole query matches the SKU pattern and exists in a
  SKU->product dict, return that product immediately (no embedding, no rerank), marked
  `match_type=exact_sku`. If it matches the pattern but doesn't exist, fall through to
  normal search and include a "SKU not found, showing similar results" notice.
- Fuzzy brand correction: compare query tokens to the brand vocabulary with rapidfuzz;
  above FUZZY_BRAND_THRESHOLD, add the corrected brand token to the BM25 query (keep the
  original too) and report the correction in the result ("showing results for nordwave").
- Price and stock constraints in the query text become filters (D-027, PARSE_QUERY_FILTERS):
  "under $50", "below 50 dollars", "over 100", "$20-$40", "between 20 and 50", "in stock".
  A number is a price only with a currency marker, or when it ends the query or a connector
  word follows ("under 50 oz", "at least 4 stars", "over 2 seats" are NOT prices). The phrase
  is removed from the text that retrieval and reranking see; explicit filter parameters win
  over the text (with a notice); a contradiction is ignored (with a notice). The applied
  constraints are returned as `query_filters`.
- Negation ("not wireless", "instead of sitting") is NOT handled in code; it is measured by
  the probe set (§14) and is helped only by LLM query expansion (§7a).

## 7a. Optional LLM query expansion (D-025)
- Purpose: raise candidate recall for natural-language queries (the review's issue 1: a
  reranker only reorders what retrieval found).
- One Claude API call per query (QUERY_EXPANSION_MODEL, structured JSON output, low effort,
  server-side refusal fallback) returns N short paraphrases and one hypothetical ideal product
  listing. `multi_query`: BM25 + dense search per paraphrase. `hyde`: dense search with the
  hypothetical listing embedded as a document. `both`: both. All lists are fused with RRF
  (§9) whatever FUSION_METHOD says. The reranker still sees the original query.
- Applies to hybrid modes only; never to exact SKUs or queries containing digits (model
  numbers and sizes are BM25's job). Answers are cached on disk (model + prompt version + N +
  query). Any API error, refusal or timeout: search without expansion, with a notice.
- Without ANTHROPIC_API_KEY, asking for expansion is a user error (ANTHROPIC_KEY_MISSING).

## 8. Retrieval
- Filters (brand, category, min_price, max_price, in_stock, min_rating) are validated
  (min <= max, prices >= 0, rating 1–5, unknown brand/category -> error with closest
  suggestions) and applied INSIDE both retrievers before ranking:
  BM25: compute scores, then mask non-matching docs before taking the top candidates.
  Dense: Qdrant payload filter (create payload indexes on brand, category, price,
  in_stock, rating).
- Dense: embed text = "{title} | {brand} | {category} > {subcategory} | {key attributes} |
  {description}". Query embeddings cached in an LRU (size 1000). Vectors normalized,
  cosine distance.
- Each retriever returns up to CANDIDATES_PER_RETRIEVER hits with rank and raw score.
- BM25 drops documents that share NO token with the fully processed query token list
  (after tokenization, SKU/model-number part expansion, normalization, and the added
  fuzzy-corrected brand token). The score's sign is NOT used: rank_bm25 0.2.2 floors negative
  IDF to epsilon*average_idf, gives IDF 0 to a term in exactly half the docs, and yields
  negative scores for every doc in a 1-document corpus (see docs/DECISIONS.md D-001).

## 9. Fusion
- RRF: score(d) = sum over lists of weight_list / (RRF_K + rank_list(d)), ranks starting
  at 1; a document missing from a list contributes 0 for that list.
- weighted_rrf uses RRF_WEIGHT_BM25 / RRF_WEIGHT_DENSE.
- convex: min-max normalize each list's raw scores to [0,1] (guard against all-equal
  scores), then alpha*dense + (1-alpha)*bm25. Implemented to show why RRF is preferred
  when score scales differ.
- Ties broken deterministically (by better individual rank, then product_id).
- Unit tests with hand-computed expected values.

## 10. Reranking
- Rerank only the top RERANK_CANDIDATES fused results, never the whole catalog.
- Reranker input text: "{title}. Brand: {brand}. Category: {category}. Price: {price}.
  {key attributes}. {description}" truncated to RERANK_MAX_DOC_TOKENS. The local reranker
  always uses this plain-text format. Cohere uses COHERE_DOC_FORMAT: `text` (this format) or
  `yaml` (the product's fields serialized as YAML, Cohere's recommended format for structured
  data); the two are compared as a dev-split ablation (§14).
- LocalCrossEncoderReranker (fastembed TextCrossEncoder): model loaded once at startup
  (lazy on first use in the CLI), batch scoring.
- CohereReranker: timeout, retries with exponential backoff on 429/5xx (trial keys are
  heavily rate-limited), result cache keyed by (query, filters, candidate ids), and
  clear error if COHERE_API_KEY is missing.
- Graceful degradation: if the reranker fails or times out, return the fused order,
  mark `reranked=false` with a reason; search never fails because of the reranker.
- Abstention (D-026): when the results were reranked and the top rerank score is below the
  reranker's dev-tuned threshold, ABSTAIN_MODE=flag keeps the results and sets
  `weak_match=true` with a notice (default: the local threshold also flags ~24% of real
  queries, so hiding would hurt); `hide` returns no hits; `off` disables it.
- Final ranking keeps the reranker score and the pre-rerank rank for --explain.

## 11. Framework parity (optional phase)
Implement the same hybrid search once with LangChain's EnsembleRetriever
(BM25Retriever + a vector retriever) and once with LlamaIndex's QueryFusionRetriever
(reciprocal rerank mode), on the same catalog and embeddings. Compare their top-10
overlap and metrics with our implementation in docs/EVALUATION.md. Verify these APIs
in the installed versions before writing code; they change often.

## 12. Search modes
bm25 | dense | hybrid | hybrid_rerank (default). The service returns SearchResult:
hits [{product_id, sku, title, brand, price, in_stock, final_score, bm25_rank,
dense_rank, fused_rank, rerank_score}], mode, match_type, corrections, notices,
reranked, weak_match, query_filters, expansions,
stage_latency_ms {analyze, expand, bm25, embed, dense, fusion, rerank}, total_ms.

## 13. CLI (`shopsearch`)
- `generate [--size N] [--seed S]`
- `index [--rebuild]`  (builds BM25 corpus + Qdrant collection; writes a manifest with
  catalog hash, embedding model, dim; skips if the catalog hash is unchanged)
- `search "QUERY" [--mode M] [--reranker local|cohere|none] [--brand B] [--category C]
  [--min-price X] [--max-price Y] [--in-stock] [--min-rating R] [--top-k N] [--explain]
  [--expand off|multi_query|hyde|both] [--json]`
- `compare "QUERY"` — prints bm25, dense, hybrid, hybrid_rerank top-5 side by side
  (best demo command)
- `eval [--split dev|test] [--compare] [--reranker ...]`; also `eval --split test --config
  shipped`, `eval --split dev --expansion`, `eval --probes`, `eval --report` (§14)
- `golden probes` — validate data/probe_queries.yaml
- `stats` — product count, brands, categories, index manifest, model names
- `golden check [--issues-only]` — validate golden queries against the catalog: rule match
  counts, unknown attribute keys/values, unanswerable/broad queries, synonym-term document
  counts, duplicate ids, splits, counts per type per split
`--explain` shows, for each hit, its rank in each list, the RRF contribution of each list,
the rerank score, and the rank change caused by reranking.
Exit codes: 0 ok (including zero results), 1 user error, 2 system error.
Friendly errors: index missing (suggest `shopsearch index`), index/model mismatch
(suggest `--rebuild`), missing Cohere key, invalid filters.

## 14. Evaluation
- Metrics: Hit@1, Hit@5, MRR@10, NDCG@10 (graded), Recall@50 (for candidate generation,
  per retriever and fused), latency p50/p95 per stage.
- `eval --compare` runs: bm25, dense, hybrid (rrf), hybrid (convex), hybrid_rerank with
  local reranker, hybrid_rerank with Cohere (skipped with a notice if no key), plus
  ablations: stemming on/off, title/brand boost on/off, RRF_K 20/60/100,
  RERANK_CANDIDATES 10/25/50, embedding query prefix on/off, Cohere document format
  text vs yaml.
- ALL ablations and tuning run on the dev split only. The test split is run once, with the
  final chosen configuration, for the mode comparison (bm25, dense, hybrid, hybrid_rerank
  local, hybrid_rerank Cohere).
- Report overall AND per query_type (this table is the main POC result), written to
  docs/EVALUATION.md with the configuration used.
- zero_result and zero_result_hard queries are scored on whether the top hit's rerank score
  falls below a threshold; report them separately (from each other and from the other
  metrics). Thresholds are tuned on
  the dev split separately per reranker (local cross-encoder logits vs Cohere 0–1 scores)
  and both are recorded in docs/EVALUATION.md. For bm25, dense and hybrid the zero_result
  metric is reported as n/a.
- Cohere eval runs are cached to disk so re-running eval doesn't spend trial quota.
- Added after the week-3 review (none of these changes final_config.json):
  - `eval --split test --config shipped` (D-029): the shipped defaults end to end (no
    overrides) as POST-HOC rows, clearly labelled and never used for selection; every row in
    README/EVALUATION names its fusion and stemming and has a one-command reproduction.
  - 95% bootstrap confidence intervals per run and paired-bootstrap CIs for key differences.
  - `eval --split dev --expansion` (D-025): expansion off vs multi_query / hyde / both on dev;
    chosen only if hybrid_rrf NDCG@10 gains > 0.005 and exact_sku / partial_model do not drop
    by more than 0.005.
  - `eval --probes` (D-028): data/probe_queries.yaml (30 zero-result, half "hard"; negation;
    price-in-text), separate from the frozen golden set and never tuned on: weak-match rate on
    zero-result vs answerable probes, negation NDCG@10, price NDCG@10 and constraint
    satisfaction@5 with query-text filter parsing on vs off.

## 15. FastAPI (last phase, thin wrapper over service.py)
- GET /search with the same parameters as the CLI (validated query params, incl. `expand`),
  GET /products/{product_id}, GET /health (indexes loaded, models loaded), GET /stats.
  Added for the demo page (D-024): GET /compare (every mode side by side, as the CLI's
  `compare`) and GET /evaluation (the saved test-split results).
- Models and indexes loaded once in lifespan; consistent error schema
  {error, code, request_id}; no stack traces to clients.
- Demo page (added 2026-11-20 for a team showcase; docs/DECISIONS.md D-020): GET /ui serves
  one static HTML file (plain JavaScript, no build step, no new dependencies) that calls the
  API only:
  - search box, mode and reranker selectors, all filters (brand, category, price range,
    in-stock, min rating), top-k;
  - compare view: bm25, dense, hybrid, hybrid_rerank top-5 in four columns, with rank
    changes highlighted;
  - explain toggle: rank in each list, RRF contribution per list, rerank score, rank change;
  - corrections, notices and per-stage latency, as the CLI shows them;
  - a read-only results tab showing the per-query-type table from docs/EVALUATION.md.
  The page never calls service.py or models directly, and shows API errors from the error schema.

## 16. Tests (default `pytest`: no network, no model downloads)
- Unit: tokenizer (SKUs, model numbers, units, stopwords with digits), query analyzer
  (SKU fast path, fuzzy brand), filters validation, each fusion method with hand-computed
  values, metrics with hand-computed values, reranker fallback behavior, generator
  determinism (same seed -> same hash), catalog validation errors.
- Integration: generate small catalog (200 products) -> index with FakeEmbedder and
  in-memory Qdrant -> search in every mode -> filters respected in every mode.
- Autouse fixture blocks non-localhost network. Real-model tests under marker `model`;
  Cohere tests under marker `live` with a hard budget of 20 calls recorded in a
  gitignored file.
- BM25 token-overlap rule: a single-product catalog returns that product for a query sharing
  a token with it; a typo'd brand query ("nordwav headphnes") matches via the fuzzy-corrected
  brand token.
- Edge cases: empty catalog, single product, all filters excluding everything, query of
  only stopwords, query that is only digits, SKU that doesn't exist, typo'd brand,
  unicode/emoji in query, top_k larger than candidates, duplicate hits from both lists
  (must appear once), Cohere 429 then success, Cohere timeout -> fused order returned.

## 17. Acceptance criteria
1. Fresh clone: `uv sync && uv run shopsearch generate && uv run shopsearch index &&
   uv run shopsearch compare "comfortable mouse for long work days"` works with no
   API keys.
2. Exact SKU queries: Hit@1 = 1.0, with no embedding or rerank call (verified by test).
3. Every filter is respected in every mode (verified by test).
4. `make lint test` passes; default tests make zero network calls.
5. docs/EVALUATION.md contains the per-query-type comparison table on the test split.
6. Results are reported honestly. If hybrid or reranking does not beat a baseline on
   some query type, explain why in EVALUATION.md. Never edit golden queries or
   test-split labels to improve scores.
7. README: setup, architecture (Mermaid diagram of the pipeline), how to run the demo,
   key findings, known limitations, next steps (text-based filter extraction, query
   routing, Qdrant native sparse vectors as a BM25 alternative, larger catalogs).

## 18. Phases (each ends with passing tests and a commit)
1. Scaffold: uv project, config, errors, models, Makefile, lint/type/test setup.
2. Generator + loader + golden queries (with determinism and validation tests).
3. Tokenizer + query analyzer + BM25 retriever + `index`/`search --mode bm25`.
4. Dense retriever (fastembed + Qdrant local) + `--mode dense`.
5. Fusion (all methods) + `--mode hybrid` + `--explain` + `compare`.
6. Rerankers (local, Cohere, noop, fallback) + `--mode hybrid_rerank`.
7. Evaluation + ablations + docs/EVALUATION.md + docs/DECISIONS.md.
8. FastAPI layer + demo page at /ui (§15).
9. (Optional) Framework parity with LangChain and LlamaIndex.
10. Week-3 review fixes (2026-11-26): optional LLM query expansion, abstention flag, price/stock
    from query text, shipped-default eval rows + confidence intervals, probe set.