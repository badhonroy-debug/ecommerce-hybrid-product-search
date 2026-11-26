# Decisions

Each entry: context, decision, consequences. Library facts were checked against installed source,
not memory. Versions probed on 2026-11-19: fastembed 0.9.1, rank-bm25 0.2.2, cohere 7.3.1,
qdrant-client 1.20.0; anthropic 2.14.0 added 2026-11-26.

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
  (Superseded by the review in D-013/D-014: now 109 = 56 generated + 53 hand-written.)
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
- (Superseded) `h-attribute-01` had no grade-2 product in the first catalog. After the vocabulary
  change in D-013 the catalog was regenerated and it now has 2 grade-2 products. `h-attribute-02`
  ("27 inch 4k monitor") is now the unanswerable one; see PROGRESS.md open issues.

## D-013 Held-out query synonyms (golden review, 2026-11-20)
- `vocab.QUERY_SYNONYMS` lists, per subcategory, synonym phrases reserved for queries. They were
  removed from the description synonym pool, so they never appear in that subcategory's catalog
  text. Covers every word you asked for: couch, earphones, notebook, bookcase, sneakers, jogging,
  sunblock.
- Generated synonym queries now draw only from these held-out phrases, skipping any phrase that
  already appears inside a hand-written query (no "sunblock" duplicate of "sunblock spf 50").
- "Key terms" of a synonym query = its BM25 tokens minus the canonical subcategory name/noun and
  minus rule attribute names/values (so "spf 50" in "sunblock spf 50" isn't flagged). A test asserts
  no key term appears in any target product's text. The test caught one real leak: "free weights"
  vs the closing sentence "Free returns within 30 days." "free weights" was dropped, so dumbbells
  keep only "hand weights".
- Some held-out words still appear in *other* subcategories ("notebook": 3 backpack descriptions,
  "desk": 70 desk products). That's allowed (they aren't targets) and is shown by `golden check`.
- shampoos has no held-out phrase ("hair wash" would share "hair" with every shampoo).

## D-014 Golden validator, new query types, frozen hand-written splits (2026-11-20)
- `shopsearch golden check` (service.check_golden_set → data/golden_check.py) validates generated +
  hand-written queries against the catalog on disk. **Errors** (exit 1): schema problems,
  duplicate ids, missing/invalid split, unknown brand/category/subcategory/filter values, attribute
  keys not used by the rule's subcategory, attribute values that don't occur there (numbers compare
  numerically, strings exactly, bools only with bools), unanswerable queries (0 grade-2 products),
  held-out synonym terms present in target products. **Warnings**: a rule matching 0 products, a
  type with < 4 test queries. **Info**: grade-2 set > 25 products.
- New query types `spelling_variant` (h-typo-03 "glowmere moisturiser", id kept) and
  `zero_result_hard` (h-zero-06..10, ids kept). Both zero-result types have no labels and are
  reported separately.
- Hand-written entries now carry `split`, assigned once by `assign_handwritten_splits` (stratified,
  seed "handwritten-split:42"); a test re-derives and compares them. Generated queries are split per
  type so that the *combined* dev/test counts differ by at most one.
- Generated `partial_model` count 11 → 12 so the four code-style queries cover every spelling:
  `QA-630`, `tr675`, `xq 320`, `om-730` (rotation MX-400 / mx400 / mx 400 / mx-400).
- Review edits applied: header text, h-semantic-01 grade-1 "any travel mug" rule removed, four
  brand-typo queries added (h-typo-04..07; Thermora water bottles exist: 7 products).

## D-029 Shipped-default eval rows, labels and confidence intervals (week-3 review, 2026-11-26)
**Context.** The review's issue 3: the README's rerank rows (0.896 local, 0.925 Cohere) were
measured on the dev-chosen final config (convex fusion, stemming on), but the API/demo ship RRF
with stemming off (D-024). The shipped default had no end-to-end row, the `hybrid_rrf` row had
stemming on, the rerank gains were measured against convex, and gaps like +0.019 were reported
without any noise estimate.
**Decision.**
- New command `eval --split test --config shipped`: every main mode with **no overrides** (only
  `hybrid_rrf` names `fusion_method=rrf` and `hybrid_convex` names `convex`, so those rows stay
  what they say even if `.env` changes). Written to `docs/eval/test_shipped_default.json` with
  `"posthoc": true`. These rows are run *after* the frozen test run and **describe** the shipped
  system; nothing is chosen from them, and `final_config.json` / `test_results.json` are untouched.
  This is a second look at the test split, which D-008 reserved for one run; it is acceptable
  because it selects nothing, and it is labelled as such everywhere.
- Every overall table now has a `config` column (fusion, stemming, expansion) and a 95% bootstrap
  CI of NDCG@10 (2000 resamples of queries, seed 0). A "is the difference real?" table gives
  paired-bootstrap CIs for the key differences (RRF vs convex, rerank vs its input, Cohere vs
  local).
- The README shows the shipped rows as the headline table and the final-config rows second,
  both labelled, each with its one-command reproduction.

## D-028 Probe set for abstention, negation and price-in-text (week-3 review, 2026-11-26)
**Context.** The review (issues 2 and 4): the zero-result accuracy of 1.000 rests on 8 test
queries (thresholds tuned on 8 dev ones), and no test covered negation or prices written in the
query. The golden set is frozen at `golden-v1` (D-017) and must not change.
**Decision.** A separate file, `data/probe_queries.yaml`: 30 zero-result probes (15 clear, 15
"hard" that share words with the catalog), 6 negation probes and 6 price-in-text probes, with
label rules in the golden syntax. Price probes state their expected constraint independently of
the parser, and every labelled product meets it. `shopsearch golden probes` validates it
(schema, labels match products, zero-result probes name no catalog subcategory, no duplicate of
a golden query). `eval --probes` runs it with the shipped config; the probe set is **never used
for tuning** (thresholds come from golden dev, the parser has no parameters), so its numbers are
held-out checks. Results: `docs/eval/probe_results.json` and a section in EVALUATION.md.

## D-027 Price and stock constraints read from the query text (week-3 review, 2026-11-26)
**Context.** The review's issue 4: "wireless keyboard under 50" returned $89 keyboards; the
retrievers and rerankers match topic words and ignore the constraint. SPEC §7 had deferred this.
**Decision.** Option A from the review: parsing in code (`shopsearch/text/query_filters.py`), no
model. Patterns: under / below / less than / cheaper than / up to / at most / max → max_price;
over / above / more than / at least / min → min_price; `$20-$40`, `$20 to $40`, `between 20 and
50` → range; "in stock" / "available now" → in_stock. To avoid false positives, a number is a
price only with a currency marker (`$`, dollars, usd, bucks) or when it ends the query or a
connector word follows ("under 50 with backlight"); so "under 40 oz", "at least 4 stars", "over 2
seats", "20-30 liters" and "27 inch" are left alone (unit-tested). The phrase is removed from
the retrieval/rerank text and applied as an ordinary filter inside both retrievers; explicit
filter parameters win (notice); contradictions are ignored (notice). The applied constraints
are returned as `query_filters`. Setting: `PARSE_QUERY_FILTERS=true`. No golden query contains a
price phrase, so golden metrics are unaffected.
**Negation** is not handled in code: rules for "not"/"without"/"instead of" are brittle, and the
review's option B (an LLM turning the query into filters) was not chosen. It is measured by the
probe set (D-028), and the LLM expansion prompt (D-025) asks for positive descriptions, which the
probe numbers can show.

## D-026 Abstention: flag weak matches by default (week-3 review, 2026-11-26)
**Context.** The review's issue 2: the zero-result thresholds were tuned on dev (D-007) but only
used inside `evaluation/`; a nonsense query still returned ten products as if they matched. The
local threshold also falsely abstains on 24% of answerable test queries (Cohere 4%).
**Decision.** `service.py` applies the threshold after a successful rerank: if the top rerank
score is below `ABSTAIN_THRESHOLD_<PROVIDER>`, the result gets `weak_match=true` and a notice.
`ABSTAIN_MODE=flag` (default) keeps the results (the review's option B: with the default local
reranker, hiding would empty the page for about 1 real query in 4); `hide` returns no hits (the
review's option A; reasonable with Cohere); `off` disables it. The default thresholds are the
dev-tuned values from `final_config.json` (a test keeps them in sync). Abstention never applies
without rerank scores (bm25/dense/hybrid, fallback to fused order, exact SKU). Evaluation runs
set `abstain_mode=off`, so ranking metrics never depend on it (zero-result scoring reads the raw
scores as before). The CLI prints "No strong match", the API returns `weak_match`, the demo page
shows a banner. Note: thresholds were tuned with convex fusion; the shipped RRF candidates differ
slightly, which the probe set (D-028) measures.

## D-025 Optional LLM query expansion with the Claude API (week-3 review, 2026-11-26)
**Context.** The review's issue 1: semantic/synonym Recall@50 ≈ 0.65 is the ceiling (the coffee
query's insulated mugs sit at dense ranks 35–47, outside the 25 reranked); reranking cannot fix
recall. The suggested fixes (multi-query, HyDE) need an LLM; SPEC §0 / CLAUDE.md forbade LLM calls.
You chose to allow one LLM use, for this.
**Decision.**
- SPEC §0 and CLAUDE.md amended: the only LLM use is optional query expansion. Off by default
  (`QUERY_EXPANSION=off`), needs `ANTHROPIC_API_KEY`, never runs in default tests (fake expander;
  the network guard would block it anyway), one `live` test (2 calls max, temp cache).
- `ClaudeQueryExpander` (`shopsearch/retrieval/query_expansion.py`), `anthropic` SDK 2.14.0
  (signatures checked in the installed package): one `client.beta.messages.create` per query,
  model `claude-sonnet-5-5` (configurable; Sonnet is enough for short rewrites and cheaper
  and faster than Opus), structured JSON output (`output_config.format` json_schema),
  `effort: low`, adaptive thinking left at the model default (Sonnet 5.5 rejects `disabled`),
  and server-side refusal fallback (`fallbacks: "default"`, beta
  `server-side-fallback-2026-07-01`). It returns N paraphrases and one hypothetical product
  listing; the prompt asks for plain catalog words, positive descriptions (resolving "instead
  of X" / "without X"), and no invented brands, prices or sizes. Answers are cached on disk
  (JSONL, gitignored) by model + prompt version + N + normalized query.
- Modes (`--expand`, API `expand=`, setting): `multi_query` searches BM25 and dense with each
  paraphrase; `hyde` searches dense with the listing embedded as a *document* (no query prefix);
  `both`. Every list is fused with RRF (`rrf_lists`), whatever FUSION_METHOD says, because score
  normalization across many lists is not meaningful. The reranker sees the original query.
- Guards: hybrid modes only; never for exact SKUs or queries containing digits (model numbers
  and sizes are where BM25 wins, and the review warned expansion can hurt identifier queries);
  any API error, refusal, timeout or bad JSON → search without expansion, with a notice.
- Selection on dev only (`eval --split dev --expansion`): off vs each mode, decided on
  hybrid_rrf NDCG@10 with the usual +0.005 bar and a guard that exact_sku / partial_model may not
  drop by more than 0.005. If a mode wins, the post-hoc shipped rows and the probe run add rows
  for it. The default stays `off` either way, because it needs a paid key.
- The review's option C (a bigger rerank pool for natural-language queries) was not built: the
  dev ablation showed 25 → 50 candidates adds +0.002 NDCG and local rerank latency scales with it.

## D-024 Phase 8: FastAPI layer and /ui demo page (2026-11-20)
- **Fusion for the API/demo: RRF** (your decision after phase 7). It is already the settings
  default (`FUSION_METHOD=rrf`), so no configuration change was needed. BM25 stemming also stays
  at its default (off): its dev gain (+0.0054) only just cleared the bar, and after the convex
  reversal gains that small aren't trusted. The evaluated "final config" in docs/eval stays as
  recorded.
- `shopsearch/api.py` is a thin wrapper over `service.py` (layering unchanged): `create_app(settings,
  service_factory, eval_dir)` lets tests inject an in-memory service; the module-level `app` loads
  `.env` only when the server starts. Run: `uv run uvicorn shopsearch.api:app` → `/ui`.
- **Lifespan:** the service, indexes and models load once at startup (`SearchService.warm_up()`
  embeds a query and loads the local reranker), so the first request doesn't pay the ~1 s model
  load. If loading fails (missing/stale index, bad config, Qdrant lock held by another process)
  the app **still starts**: `/health` returns 503 with the error code and hint, and every endpoint
  answers 503 in the error schema. The page stays reachable and can explain the problem.
- **Error schema:** `{"error", "code", "request_id", "hint"}` for every error. `hint` (nullable)
  extends SPEC §15's three fields, because the CLI's hints ("did you mean: Nordwave?", "run
  `shopsearch index`") are just as useful to API clients. Status mapping: user errors 400,
  PRODUCT_NOT_FOUND / EVAL_RESULTS_MISSING 404, index/config/Qdrant-lock problems 503, request
  validation 422 (INVALID_REQUEST), system errors 500. Unexpected exceptions → 500 INTERNAL_ERROR
  with a fixed message, logged server-side with the request id; no exception text or traceback
  reaches the client (tested). `X-Request-ID` is accepted from the client or generated, and echoed.
- **Concurrency:** searches are serialized with a lock. The LRU query cache (OrderedDict) and the
  local Qdrant client aren't safe for concurrent use, and this is a single-user demo. A
  production version would use server Qdrant and a thread-safe cache.
- **Extra endpoints for the page:** `GET /compare` (all four modes, like the CLI command) and
  `GET /evaluation` (compact view of docs/eval/test_results.json). SPEC §15 updated.
- **Page** (`shopsearch/web/index.html`, D-020): one static file, inline CSS/JS, no external URLs
  (works offline), light/dark via `prefers-color-scheme`. It only calls `/health`, `/stats`,
  `/search`, `/compare`, `/evaluation`; a test checks that each of those routes exists. API text is
  inserted as text nodes (never parsed as HTML), so product data can't inject markup. Tabs: Search
  (all filters, explain columns, rerank badge, notices, latency chips), Compare modes (four columns
  with provenance and ▲/▼ rank changes), Evaluation results (overall, per-type NDCG@10,
  zero-result).
- `stats` CLI command (SPEC §13, deferred in phase 3) now exists, sharing `SearchService.stats()`
  with `/stats`.
- Result JSON files are now written with LF line endings (phase 7 follow-up).

## D-023 Phase 7: evaluation design (2026-11-20)
- **Metric definitions:** relevant = grade ≥ 1 for Hit@k, MRR@10 and Recall@50; NDCG@10 uses gains
  2^grade − 1 against the ideal ordering of all labels. Every run asks for the top 50
  (MAX_TOP_K), so Recall@50 measures candidate generation per retriever and for the fused list,
  and the other metrics use the top 10. "Overall" = mean over answerable queries; zero-result
  types are scored separately (D-007). Latency p50/p95 uses linear-interpolation percentiles over
  the queries where a stage actually ran, after one warm-up query per run.
- **Selection rule** (dev only, D-008): the deciding run's dev NDCG@10 compares each knob's
  alternatives one at a time against the defaults. A knob changes only if the gain exceeds 0.005
  (to avoid chasing noise on ~50 answerable dev queries). Knobs and deciding runs:
  fusion_method (rrf vs convex) → hybrid; BM25 stemming and title/brand boosts (2/2 vs 1/1) →
  hybrid (bm25 reported too); RRF_K 20/60/100 → hybrid; query prefix on/off → hybrid (dense
  reported too); RERANK_CANDIDATES 10/25/50 → hybrid_rerank local; Cohere doc format text/yaml →
  hybrid_rerank cohere. No joint search over combinations (documented limitation).
- **Zero-result thresholds:** tuned on dev runs that already use the final configuration,
  maximizing balanced accuracy = (share of zero-result queries below the threshold + share of
  answerable queries above it) / 2. Ties go to the lowest threshold. An exact-SKU match counts as
  +∞ (never abstains); no hits counts as abstaining. Both thresholds go into final_config.json.
- **Test split:** `eval --split test` loads final_config.json and refuses if it's missing or if the
  catalog/golden sha256 differ from when it was tuned. It runs bm25, dense, hybrid_rrf,
  hybrid_convex, hybrid_rerank local and hybrid_rerank cohere with the final overrides. No tuning.
- **Cohere under a trial key:** the eval workbench throttles real calls (`--cohere-rpm`, default 9)
  and retries 5× with 5/10/20/40/80 s backoff (CLI search keeps the fast 3× / 0.5 s policy). The
  service time limit is raised to 900 s *for evaluation only*, because the throttle sleeps inside
  `rerank()`; otherwise throttled calls would time out into silent fallbacks. Any remaining fallback
  is counted per run ("not reranked"). Cached calls skip the throttle.
- **Latency caveats:** the local reranker is memoized across runs (identical candidate lists are
  scored once), and Cohere latency includes throttle waits or ≈ 0 from the cache, so only
  first-computation runs give meaningful rerank latency. The report says so.
- **Bug caught by a test before any results were used:** exact-SKU queries skip reranking by
  design, but the first version counted them as reranker *fallbacks*. Fixed (the flag is only set
  when a rerank was attempted); the interrupted first dev run was discarded and re-run, reusing its
  10 cached Cohere results.
- Files: `docs/eval/dev_results.json`, `docs/eval/final_config.json`, `docs/eval/test_results.json`
  (committed); `docs/EVALUATION.md` tables are rendered between markers by `eval --report`, and
  the hand-written analysis around them is preserved.
- **Outcome (2026-11-20):** dev selected `fusion_method=convex` (+0.0187) and `bm25_stemming=True`
  (+0.0054); everything else stayed at its default. Thresholds: local −1.559, Cohere 0.127. The
  test split ran once. **Convex reversed on test** (0.852 vs RRF 0.866 NDCG@10): its dev gain came
  from `partial_model`, where dev RRF happened to be weak. This is reported as-is; the configuration
  was **not** changed after seeing test (that would be tuning on test). Recommendation for any
  future run: keep RRF as the default and require a larger margin or more data before switching.
- Cohere usage: 216 real calls in total (1 phase-6 CLI check, 9 in the interrupted dev run, 152 dev,
  53 test, 1 live test). 0 queries fell back to the fused order; the disk cache holds 215 results,
  so re-running the evaluation costs no quota.

## D-022 Phase 6: rerankers, hybrid_rerank, graceful fallback (2026-11-20)
Verified in the installed versions before coding: fastembed's `TextCrossEncoder.__init__`
downloads the model even with `lazy_load` (same as TextEmbedding). Cohere (7.3.2) errors are
`ApiError` subclasses with `status_code` (429 → `TooManyRequestsError`); timeouts and connection
problems surface as `httpx.TransportError`.
- **Local** (`Xenova/ms-marco-MiniLM-L-6-v2`): built on first use, so bm25/dense/hybrid runs and
  default tests never download it. Plain-text docs (SPEC §10 format), truncated to
  RERANK_MAX_DOC_TOKENS whitespace tokens. Scores are raw logits (often negative), so the
  zero-result threshold must be tuned per reranker (D-007).
- **Cohere** (`rerank-v5.0-pro`): `ClientV2.rerank(model, query, documents, top_n,
  max_tokens_per_doc, request_options={max_retries: 0})`. Our own retries: up to 3, exponential
  backoff 0.5 s × 2^n with up to 25% jitter, on 429 / 5xx / transport errors only (401/400 fail
  immediately). The client is built lazily, and `api_calls` counts every real HTTP attempt.
  Doc format is COHERE_DOC_FORMAT (text = SPEC §10 text; yaml = product fields as YAML; D-004).
- **Cohere cache:** JSONL at the new setting `COHERE_CACHE_PATH` (default
  `./.cache/cohere_rerank.jsonl`, gitignored), loaded once and appended to. **Key = sha256(model,
  doc format, query, exact document texts)**. Deviation from SPEC §10's "(query, filters,
  candidate ids)": given the same documents Cohere's answer cannot depend on the filters, so the
  exact texts are the more precise key (they also invalidate the cache if the product text changes).
- **Time limit and fallback (service):** the reranker runs in a worker thread with
  RERANK_TIMEOUT_S. `load()` (model download/load) runs *before* the time limit, so a first-time
  download doesn't count as a timeout. Any exception or timeout keeps the fused order:
  `reranked=false`, `rerank_skipped_reason` set, and a "showing fused order: …" notice. Search
  never fails because of the reranker. A missing COHERE_API_KEY with `--reranker cohere` is a
  **user error** (COHERE_KEY_MISSING, exit 1) raised before searching: it's a configuration
  problem, not a runtime failure.
- Only the top RERANK_CANDIDATES fused results are reranked; hits beyond that keep their fused
  order with `rerank_score = null`. `final_score` is the rerank score for reranked hits. Explanation
  carries `rerank_score`, `rerank_rank` and `rank_change = fused_rank - rerank_rank`.
  RERANK_PROVIDER=none keeps the fused order (reason "RERANK_PROVIDER=none: fused order kept", no
  warning notice). `SearchResult` gained a `reranker` field (which provider produced the order).
- Tests never construct the real cross-encoder: the autouse fixture also replaces
  `factory.build_local_reranker`. Live Cohere tests have a hard budget of 20 calls in
  `.live_budget.json` (gitignored) and refuse to run past it.
- **Observed (hand-run, not evaluation):** on "comfortable mouse for long work days" the local
  reranker promotes the silent ergonomic WX-120 from fused #3 to #1. On "something to keep coffee
  hot all morning" **neither reranker can help**: local and Cohere agree on coffee makers, because
  no insulated travel mug is in the hybrid top-25 (BM25: none in its top 50; dense: ranks 35-47).
  That's a candidate-generation/recall limit, which phase 7's Recall@50 and RERANK_CANDIDATES
  ablation will quantify.
- **Latency (this CPU):** local reranking of 25 candidates ≈ 0.55-1.1 s warm (model inference;
  the worker thread adds nothing measurable), plus ≈ 1 s model load in a fresh process. Cohere:
  ≈ 1.2 s per uncached call, ≈ 0 when cached. Reranking dominates hybrid_rerank latency.
- Cohere usage so far: 2 real calls (1 live test, 1 CLI check); budget file shows 1/20 (only live
  tests count against it).

## D-021 Phase 5: fusion, hybrid mode, --explain, compare (2026-11-20)
- `retrieval/fusion.py` holds pure functions (no I/O), so `service.py` may use them directly.
  `rrf` uses weights 1/1 and ignores RRF_WEIGHT_*; `weighted_rrf` uses RRF_WEIGHT_BM25/DENSE;
  `convex` = alpha × minmax(dense) + (1 − alpha) × minmax(bm25). The method comes from
  FUSION_METHOD (no CLI flag; evaluation sets it per run).
- **Convex all-equal guard:** a list whose scores are all equal (including a single hit)
  normalizes to 1.0, not 0 or NaN, since nothing distinguishes them. A product missing from a
  list gets 0 for that list in every method.
- **Ties:** score, then better individual rank (min of its ranks), then product_id, which is fully
  deterministic. A duplicate id inside one list keeps its best rank; a product found by both
  lists appears once.
- `Explanation.bm25_rrf_contribution` / `dense_rrf_contribution` hold each list's share of the
  fused score for **every** method (for convex: the weighted normalized score). They always add
  up to `final_score` (tested). The field names are kept from models.py.
- Hybrid runs both retrievers with the same validated filters, then fuses
  CANDIDATES_PER_RETRIEVER × 2 candidates at most. When one side returns nothing, the result
  carries a notice ("hybrid shows dense results only"). The query embedding is cached, so
  `compare` embeds once for the dense and hybrid columns.
- `compare QUERY [--top-k N]` (SPEC §13; no filters, as specified) runs every mode via
  `SearchService.compare`. Unavailable modes (hybrid_rerank until phase 6) show the reason in
  their column instead of failing the command. Hybrid cells show "bm25 #x / dense #y".
- A unit test documents why RRF is preferred when score scales differ: one BM25 outlier pushes a
  product ranked #2 by *both* lists to last place under convex, while RRF ranks it #2.
- Observed by hand (not evaluation): on "tr675 smartwatches" hybrid fixes dense's sibling
  confusion (TR-675 #1), but positions 2-3 go to products both lists ranked moderately rather than
  dense's TR-670. RRF rewards agreement between lists; phase 7 will show whether that helps per
  query type.

## D-020 Scope change: demo page at /ui in phase 8 (2026-11-20)
**Context.** You want to show the project to the team. SPEC.md had no frontend; the
side-by-side story (bm25 vs dense vs hybrid vs reranked) only exists once phase 6 is done.
**Decision (option A).** Phase 8 also delivers a demo page: one static `shopsearch/web/index.html`
served by FastAPI at `GET /ui`. It uses plain JavaScript, no Node/build step and no new Python
dependencies, and talks to the API only (UI → API → service; layering unchanged). Features:
search + all filters, a four-column compare view with rank changes, an explain toggle, notices,
corrections and latency, and a read-only tab with the phase 7 per-query-type results. Phase order
is unchanged (evaluation in phase 7 comes first, so the demo can show measured numbers).
Rejected: option B (API/UI before evaluation: earlier demo but no numbers); a Streamlit or React
app (new heavy dependencies and a build step for a POC demo).
**Consequences.** SPEC §2, §15 and §18 updated. Phase 8 tests will also cover `/ui` (served,
reachable offline, no external assets) and the API calls the page relies on.

## D-019 Phase 4: dense retrieval (fastembed + local Qdrant) (2026-11-20)
Verified in the installed versions (fastembed 0.9.1, qdrant-client 1.20.0) before coding:
- `TextEmbedding.__init__` **downloads the model even with `lazy_load=True`** (that flag only delays
  the ONNX session). So `FastEmbedEmbedder` constructs `TextEmbedding` on the first embed call:
  bm25-only runs and every default test never download. `cache_dir` is always passed explicitly;
  a model test confirms the files land in FASTEMBED_CACHE_PATH and nothing goes to the system temp dir.
- For bge-small-en-v1.5, `query_embed(x) == embed(x)`: confirmed against the real model by a
  `model` test. We call `embed()` for queries and documents and add EMBED_QUERY_PREFIX ourselves,
  exactly once (never if the text already starts with it), so no double prefix is possible.
- fastembed output is already L2-normalized; we normalize again (float32, read-only arrays).
- Qdrant point ids must be int/UUID: the point id is the catalog position and `product_id` lives
  in the payload. Payload: product_id, brand, category, subcategory, price, in_stock, rating.
- **Local Qdrant ignores payload indexes** (it warns: "Payload indexes have no effect in the local
  Qdrant"). They are still created (SPEC §8; needed if this moves to server Qdrant), with that one
  warning suppressed. Filtering happens in Qdrant's payload filter, before the top-k cut. A test
  checks that every filter returns exactly the set the Python predicate selects.
- Embed text = "{title} | {brand} | {category} > {subcategory} | {key attributes} | {description}".
  Key attributes are "name: value", bool attributes appear by name only when true, and the model
  number is left out (it's in the title).
- Dense mode embeds the cleaned query **without** fuzzy brand corrections, as a pure dense baseline
  (corrections only feed BM25). Stopword-only queries return nothing in every mode, because
  embedding "the and of" would return arbitrary products. The exact-SKU fast path never embeds.
- Query cache: `CachedEmbedder` LRU, size 1000 (SPEC §8). Documents are not cached.
- Manifest v2 has **per-part sections** (`bm25`, `dense`), so changing the embedding model rebuilds
  only the dense part and changing BM25 boosts rebuilds only the corpus. The dense section holds
  model, dim, `document_version`, collection. The query prefix is informational only (it affects
  queries, not stored vectors). Loading also checks the Qdrant point count against the catalog.
- **Local Qdrant holds a file lock**: the CLI closes it after each command (`SearchService` is a
  context manager), and a lock conflict raises RETRIEVER_FAILED with a hint.
- Test safety net: an autouse fixture replaces `factory.build_embedder` with `FakeEmbedder` in
  every non-`model` test, in addition to the network block.
- Windows: huggingface_hub can't symlink without Developer Mode, so it copies files and warns
  each download. Harmless, so the warning is silenced via HF_HUB_DISABLE_SYMLINKS_WARNING.
- Measured (this machine): full dense index of 1,500 products ≈ 77 s wall time, mostly embedding.
  Per query when warm: embed ≈ 7 ms, Qdrant ≈ 5 ms, cache hit ≈ 0.02 ms. The first query in a
  process pays ≈ 250-280 ms of model load; every one-shot CLI search pays it.

## D-018 Phase 3: BM25 retrieval, query analysis, index (2026-11-20)
- **BM25 document** = title × BM25_TITLE_BOOST + brand × BM25_BRAND_BOOST + SKU + category +
  subcategory + attribute values (booleans excluded) + tags + description, all through the SPEC §6
  tokenizer. **Candidate rule** (D-001): documents sharing ≥ 1 processed query token, via an
  inverted index. Only those are scored, with `BM25Okapi.get_batch_scores` (same formula as
  `get_scores`, checked in the installed source). Filters are applied before ranking. Ties break by
  product_id. Query tokens are de-duplicated (rank_bm25 would otherwise count a repeated token
  twice).
- **SKU is indexed** (whole + parts, unboosted). SPEC §6's tokenizer rule for SKUs implies it, and it
  lets a not-found SKU fall through to the same brand/category ("similar results").
  **Known artifact:** brand code `OAK` (Oakhaven) equals the material word "oak". On "oak desk" all
  14 oak desks still take ranks 1-14, but Oakhaven's get a small edge and non-oak Oakhaven items
  take ranks 15-26. Kept (spec behavior, frozen catalog); phase 7 can measure an SKU-field ablation.
- **Small corpora:** with 2-3 documents the average IDF is negative, so the epsilon floor is
  negative too and longer documents outrank shorter ones. Ranking tests therefore use a background
  of generated products; a test asserts that background has a positive average IDF.
- **Corpus** persisted as JSON (`indexes/bm25_corpus.json`); BM25Okapi is rebuilt on load (about 0.1 s for
  1,500 docs). k1/b are applied at load, so changing them needs no rebuild. The **manifest** stores the
  catalog sha256, the tokenization settings (boosts, stemming) and `bm25_document_version`.
  `index` rebuilds when any of them changes (bumping the version forced a rebuild after the SKU
  field was added) and skips otherwise; `--rebuild` forces it. Searching a missing or stale index
  raises INDEX_MISSING / INDEX_MISMATCH with a hint.
- **Query analyzer:** removes control/format characters, collapses whitespace, and returns
  QUERY_EMPTY / QUERY_TOO_LONG / QUERY_PUNCTUATION_ONLY. Emoji-only queries count as
  punctuation-only; emoji inside a query are fine. The exact-SKU check is case-insensitive.
  Fuzzy brand correction uses rapidfuzz `fuzz.ratio` (0-100) on alphabetic tokens of ≥ 4
  characters that are **not already catalog vocabulary**, so real words are never "corrected".
  The original token is kept and the brand token added; the result reports
  "showing results for <brand>".
- **Exact-SKU fast path** skips retrieval entirely (tested with a retriever that fails if called,
  on all 11 frozen exact_sku golden queries). If the SKU exists but the filters exclude it, the result
  is empty with a notice. Filters are never bypassed.
- **Modes:** only `bm25` is served now. Other modes raise MODE_NOT_AVAILABLE ("arrives in phase N",
  hint `--mode bm25`). The CLI default stays `hybrid_rerank` as SPEC §12 says.
- **Layering:** `SearchService` takes Protocol-typed retrievers plus the concrete `QueryAnalyzer`
  (pure text logic, no model). `service.open_search_service` imports `factory` lazily to avoid the
  circular import, since factory constructs SearchService. `service.build_request` turns model
  validation errors into INVALID_FILTER / INVALID_TOP_K.
- `stats` (SPEC §13) is not built yet; planned with the API phase, where `/stats` needs the same data.

## D-017 Golden set frozen: git tag `golden-v1` (2026-11-20)
- Added 12 approved hand-written queries: h-spelling-01..07 (spelling_variant), h-zero-12..13
  (zero_result), h-zero-14..16 (zero_result_hard).
- Splits: option A. `assign_handwritten_splits` was re-run over the final 65 hand-written queries.
  6 existing queries moved (h-synonym-01 dev→test, h-synonym-02 test→dev, h-zero-05 dev→test,
  h-zero-11 test→dev, h-zero-08 test→dev, h-zero-09 dev→test). No evaluation had been run, so
  nothing leaked.
- Final set: 121 queries (63 dev / 58 test); every type has ≥ 4 test queries. `golden check`:
  0 errors, 0 warnings, 22 info.
- Frozen files and SHA-256 (pinned by `tests/integration/test_golden_frozen.py`):
  - `data/golden_handwritten.yaml` a5fbbc231ae87962fc7b10e0c1c7ed6c84cdd9d8d1ccdb29f34f49ecf38cdbf5
  - `data/golden_queries.jsonl` 229e2aabcc58c9c5f127c403b168967a5963620a7eaebc13fdb6b73b4fe030e6
  - `data/catalog.jsonl` de86d5ce0d90c13fcea9fbc01c650cb7ed1105653a47aae834f2cf77f36f9dfe
  The catalog is pinned too, because the labels are only valid for this exact catalog.
- From now on these files are **read-only**. The generator, vocabulary, golden-generation code and
  seeds must not change in a way that alters them; the pin test and the regeneration test both
  fail if they do. Any future change to the golden set would be a new, separately reported
  version (golden-v2), never an edit of v1.

## D-016 Validator extensions and h-attribute-02 (2026-11-20)
- h-attribute-02 changed (your decision (a)) to "24 inch 4k monitor": grade 2 = 24" 4K (5),
  grade 1 = other 24" (5). Generator unchanged (catalog sha256 de86d5ce… unchanged).
- `golden check` now verifies every spelling_variant query against `BRITISH_TO_AMERICAN`: the
  British form must occur in 0 catalog documents, and the American form must occur on every
  grade-2 target. Counts are printed. A query with no known British word is an error.
- Zero-result types: matching any subcategory (canonical name, noun, description synonym or
  held-out synonym, with light stemming) is an error; per-term catalog document counts are printed.
- zero_result vs zero_result_hard is **semantic nearness, set by a human**: "wedding dress" is
  near apparel but shares no word with the catalog, while "dry dog food" shares "dry"/"food" but
  is out of domain. Lexical overlap is a different axis (whether BM25 returns hits), so it is
  reported as info and not enforced. An earlier draft of this check enforced lexical overlap as
  the definition; it was wrong for your tags and was changed before anything was applied.

## D-015 Tokenizer built early (2026-11-20)
The synonym check counts terms "after the BM25 tokenizer", so `text/normalize.py` and
`text/tokenizer.py` (SPEC §6: SKU whole+parts, model numbers whole+parts+joined, inch units,
stopwords that never drop digit tokens, optional light stemming) were built in this review rather
than in phase 3, with their unit tests. Phase 3 reuses them. Tokenizer details: hyphenated words are
kept whole and split; boolean attribute values are not indexed as text; the SKU is not part of
product text (the exact-SKU fast path handles it).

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
