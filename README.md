# ShopSearch

E-commerce hybrid product search POC: **BM25** for SKUs, brands and model numbers + **dense
semantic search** (fastembed `bge-small-en-v1.5` + local Qdrant), fused with **Reciprocal Rank
Fusion**, then **reranked** by a local cross-encoder or **Cohere Rerank**. Its purpose is to
*measure* when each part helps, per kind of query, on a synthetic catalog with a frozen golden set.
No Docker, CPU only. The only LLM use is **optional** query expansion with the Claude API (off by
default; see "Review fixes" below).

## Setup (Windows / PowerShell)

```powershell
uv sync
Copy-Item .env.example .env
# edit .env: FASTEMBED_CACHE_PATH is required (a persistent folder, not the system temp dir);
# COHERE_API_KEY is optional (only for --reranker cohere and Cohere evaluation rows)
# ANTHROPIC_API_KEY is optional (only for --expand / QUERY_EXPANSION query expansion)
uv run shopsearch generate      # writes data/ (deterministic; identical to the committed files)
uv run shopsearch index         # BM25 corpus + Qdrant vectors (~80 s; downloads bge-small once)
uv run shopsearch compare "comfortable mouse for long work days"
```

The first search with reranking downloads the MiniLM cross-encoder (~80 MB) into
`FASTEMBED_CACHE_PATH`. No API key is needed for anything except the Cohere reranker.

## Demo commands

| command | what it shows |
|---|---|
| `shopsearch compare "QUERY"` | bm25, dense, hybrid and hybrid_rerank top-5 side by side (best demo) |
| `shopsearch search "QUERY" --explain` | ranks in each list, RRF contributions, rerank score and rank change |
| `shopsearch search NRD-ELE-97826` | exact-SKU fast path (no embedding, no rerank) |
| `shopsearch search "nordwav headphones" --mode hybrid` | fuzzy brand correction ("showing results for nordwave") |
| `shopsearch search couch --mode bm25` vs `--mode dense` | a held-out synonym: BM25 finds nothing, dense finds sofas |
| `shopsearch search "wireless keyboard" --max-price 50 --in-stock` | filters, applied inside both retrievers |
| `shopsearch search "..." --reranker cohere` | Cohere Rerank (cached on disk) |
| `shopsearch search "wireless keyboard under 50"` | price in the query text becomes a filter |
| `shopsearch search "zzqx flurb"` | "No strong match": the best rerank score is below the threshold |
| `shopsearch search "something to keep coffee hot" --mode hybrid --expand multi_query` | LLM query expansion (needs `ANTHROPIC_API_KEY`) |
| `shopsearch golden check` / `golden probes` | validate the golden set / the probe set |
| `shopsearch eval --split dev --compare` / `--split test` | the evaluation (see docs/EVALUATION.md) |
| `shopsearch eval --split test --config shipped` | the shipped defaults end to end (post-hoc rows) |
| `shopsearch eval --split dev --expansion` / `eval --probes` | query expansion study / probe set |

Exit codes: 0 ok (also for zero results), 1 user error (bad filter, missing index or key),
2 system error.

## API and demo page

```powershell
uv run uvicorn shopsearch.api:app            # then open http://127.0.0.1:8000/ui
```

| endpoint | purpose |
|---|---|
| `GET /ui` | demo page: Search (filters, explain), Compare modes (4 columns), Evaluation results |
| `GET /search?q=...&mode=&reranker=&expand=&brand=&category=&min_price=&max_price=&in_stock=&min_rating=&top_k=&explain=` | same parameters as the CLI; the result also has `weak_match`, `query_filters`, `expansions` |
| `GET /compare?q=...&top_k=5` | every mode side by side |
| `GET /products/{product_id}` | one product |
| `GET /health` · `GET /stats` · `GET /evaluation` | readiness and loaded models · catalog/config/index manifest · saved test results |
| `GET /docs` | interactive OpenAPI docs (FastAPI) |

Errors always look like `{"error": ..., "code": "UNKNOWN_BRAND", "request_id": ..., "hint": ...}`.
Models load once at startup (~2 s). The local Qdrant index allows one process at a time, so stop the
server before running `shopsearch search` / `index` from the CLI.

## Architecture

```mermaid
flowchart LR
    Q[query + filters] --> A[QueryAnalyzer<br/>validate · exact-SKU · fuzzy brand<br/>price/stock from text]
    A -->|exact SKU| SKU[SKU fast path] --> R[SearchResult]
    A -.->|optional, no digits| X[Query expansion<br/>Claude: paraphrases · HyDE · disk cache]
    X -.-> B
    X -.-> E
    A --> B[BM25 retriever<br/>rank_bm25 · boosted fields · filter mask]
    A --> E[Embedder<br/>bge-small · query prefix · LRU cache]
    E --> D[Dense retriever<br/>local Qdrant · payload filter]
    B -->|top 50 per list| F[Fusion<br/>RRF · weighted RRF · convex]
    D -->|top 50 per list| F
    F -->|top 25| RR[Reranker<br/>MiniLM cross-encoder · Cohere · none]
    RR -->|timeout / error: fused order| R
    RR -->|top score below threshold| W[weak_match flag]
    W --> R
    F --> R
```

- `cli.py` and `api.py` call only `service.py`; `service.py` depends on the Protocols in
  `interfaces.py`; `factory.py` is the only module that constructs concrete components.
- Indexes live in `indexes/` (gitignored) behind a manifest. `index` rebuilds only the stale part
  (BM25 corpus or Qdrant collection); a missing or stale index gives a friendly error with a hint.
- Every tunable is a setting (`.env.example` lists them all); the decisions behind each design
  choice are in `docs/DECISIONS.md`.

## Development

```powershell
make lint test     # ruff + mypy strict + offline tests (no network, no model downloads)
make test-model    # real fastembed embedder + cross-encoder
make test-live     # real Cohere calls (hard budget of 20, tracked in .live_budget.json)
                   # + one Claude query-expansion call (skipped without ANTHROPIC_API_KEY)
```

## Key findings

From `docs/EVALUATION.md`, test split (58 queries, 50 answerable). **What ships** (the defaults:
RRF, stemming off), post-hoc rows that nothing was tuned on; reproduce with
`uv run shopsearch eval --split test --config shipped`:

| run | config | NDCG@10 (95% CI) | Hit@1 | Recall@50 |
|---|---|---|---|---|
| bm25 | stemming off | 0.772 (0.668–0.866) | 0.840 | 0.829 |
| dense | - | 0.855 (0.776–0.923) | 0.880 | **0.917** |
| hybrid | rrf, stemming off | 0.863 (0.791–0.931) | 0.920 | 0.909 |
| hybrid + local MiniLM rerank | rrf, stemming off | 0.901 (0.837–0.958) | 0.940 | 0.909 |
| hybrid + Cohere rerank | rrf, stemming off | 0.926 (0.868–0.975) | 0.960 | 0.909 |
| hybrid + LLM expansion (`multi_query`) | rrf, stemming off | 0.934 (0.883–0.972) | **0.980** | **0.949** |
| hybrid + expansion + Cohere rerank | rrf, stemming off | **0.954** (0.904–0.989) | **0.980** | **0.949** |

The expansion rows use the mode chosen on dev (`eval --split dev --expansion`, D-025); expansion is
optional and off by default because it needs an Anthropic key and adds ≈ 2.5 s per uncached query.

The configuration chosen on dev (convex fusion + stemming, D-023), run once on test; reproduce with
`uv run shopsearch eval --split test`:

| run | config | NDCG@10 | Hit@1 | Recall@50 |
|---|---|---|---|---|
| hybrid | rrf, stemming on | 0.866 | 0.920 | 0.910 |
| hybrid | convex, stemming on | 0.852 | 0.900 | 0.911 |
| hybrid + local MiniLM rerank | convex, stemming on | 0.896 | 0.920 | 0.911 |
| hybrid + Cohere rerank | convex, stemming on | 0.925 | 0.980 | 0.911 |

- **BM25 wins** on exact identifiers and literal attributes: partial model numbers (dense blurs
  one-character siblings like TR-675/TR-670) and attribute values such as `4k`, `27in`, `queen`.
- **Dense wins** on held-out synonyms (BM25 Recall@50 0.17 vs 0.66), British spellings (0.48 vs 0.97
  NDCG) and semantic paraphrases.
- **RRF fusion** gives the best un-reranked system at ~1 ms extra. It can dilute dense on
  spelling variants, where BM25 adds noise.
- **Reranking is the biggest gain** (+0.038 local, +0.063 Cohere over the shipped RRF input; both
  significant by paired bootstrap), but it can't fix recall: semantic/synonym Recall@50 ≈ 0.65 is
  the real ceiling. Local reranking costs ≈ 0.6 s. Cohere vs local (+0.025) is within noise here.
- **LLM query expansion lifts that ceiling:** `multi_query` (3 Claude paraphrases) raises
  Recall@50 0.909 → 0.949, semantic NDCG 0.645 → 0.946 and synonym 0.552 → 0.920, with model-number
  queries unchanged. With expansion the local reranker *lowers* the score (0.934 → 0.920); Cohere
  still helps (0.954).
- **Probe set (42 held-out queries):** price phrases in the query text take price NDCG from 0.50
  to 1.00; weak-match flags catch every obvious nonsense query but only 67% (local) / 80% (Cohere)
  of look-alikes; negation stays weak (NDCG 0.28–0.55).
- **Zero-result detection:** both rerankers catch all no-match queries, but the local threshold
  also rejects 24% of real queries (Cohere: 4%).
- **Honest reversal:** convex fusion won on dev (+0.019) but lost to RRF on test; the bootstrap CIs
  now show RRF vs convex is within noise on both configs. Gaps under ~0.03 NDCG on ~50 queries are
  not trustworthy, and RRF is the safer default.

## Known limitations

- **Synthetic catalog** (1,500 products, 20 fictional brands) and a 121-query golden set:
  numbers are directional, per-type slices are small (8–16 queries), and labels come from rules.
- **Local Qdrant** is brute-force (payload indexes are ignored) and holds a file lock, so the CLI and
  the API can't use the same `indexes/` at the same time.
- **CPU reranking is slow**: the MiniLM cross-encoder takes ~0.6–1.1 s for 25 candidates here.
- **Rerankers can only reorder what retrieval found**: if no relevant product is in the top 25
  fused candidates, reranking cannot help (see the coffee-mug example in docs/EVALUATION.md).
- SKUs are indexed for BM25, so brand codes collide with words (`OAK` = Oakhaven vs "oak").
- Query-text filters cover price and stock only ("under $50", "$20-$40", "in stock"); brand,
  category and rating still need explicit parameters.
- **Negation** ("not wireless", "instead of sitting") is not understood by BM25, the embedder or
  either reranker (probe NDCG 0.28–0.55). LLM query expansion helps a little (local 0.33 → 0.50).
- Weak-match flags use thresholds tuned on 8 dev zero-result queries; with the local reranker
  they also flag roughly 1 real query in 4, so the default is to flag, not hide.

## Next steps

- **Query routing**: send SKU/model-number-like queries to BM25-heavy fusion and natural-language
  queries to dense-heavy fusion, instead of one fusion for all.
- **Qdrant native sparse vectors** (BM25/SPLADE) as an alternative to rank_bm25, so both
  retrievers live in one engine with server-side filtering.
- **Larger catalogs** and a server Qdrant (payload indexes, concurrency), plus GPU or smaller
  rerankers to bring reranking latency down.
- Server Qdrant + a thread-safe query cache so the API can serve concurrent requests (the
  demo serializes searches with a lock).
