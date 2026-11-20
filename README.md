# ShopSearch

E-commerce hybrid product search POC: **BM25** for SKUs, brands and model numbers + **dense
semantic search** (fastembed `bge-small-en-v1.5` + local Qdrant), fused with **Reciprocal Rank
Fusion**, then **reranked** by a local cross-encoder or **Cohere Rerank**. Its purpose is to
*measure* when each part helps, per kind of query, on a synthetic catalog with a frozen golden set.
No LLM calls, no Docker, CPU only.

## Setup (Windows / PowerShell)

```powershell
uv sync
Copy-Item .env.example .env
# edit .env: FASTEMBED_CACHE_PATH is required (a persistent folder, not the system temp dir);
# COHERE_API_KEY is optional (only for --reranker cohere and Cohere evaluation rows)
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
| `shopsearch golden check` | validates the golden set against the catalog |
| `shopsearch eval --split dev --compare` / `--split test` | the evaluation (see docs/EVALUATION.md) |

Exit codes: 0 ok (also for zero results), 1 user error (bad filter, missing index or key),
2 system error.

## API and demo page

```powershell
uv run uvicorn shopsearch.api:app            # then open http://127.0.0.1:8000/ui
```

| endpoint | purpose |
|---|---|
| `GET /ui` | demo page: Search (filters, explain), Compare modes (4 columns), Evaluation results |
| `GET /search?q=...&mode=&reranker=&brand=&category=&min_price=&max_price=&in_stock=&min_rating=&top_k=&explain=` | same parameters as the CLI |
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
    Q[query + filters] --> A[QueryAnalyzer<br/>validate · exact-SKU · fuzzy brand]
    A -->|exact SKU| SKU[SKU fast path] --> R[SearchResult]
    A --> B[BM25 retriever<br/>rank_bm25 · boosted fields · filter mask]
    A --> E[Embedder<br/>bge-small · query prefix · LRU cache]
    E --> D[Dense retriever<br/>local Qdrant · payload filter]
    B -->|top 50| F[Fusion<br/>RRF · weighted RRF · convex]
    D -->|top 50| F
    F -->|top 25| RR[Reranker<br/>MiniLM cross-encoder · Cohere · none]
    RR -->|timeout / error: fused order| R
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
```

## Key findings

From `docs/EVALUATION.md` (test split, 58 queries; the configuration was tuned on dev only):

| run | NDCG@10 | Hit@1 | Recall@50 |
|---|---|---|---|
| bm25 | 0.771 | 0.840 | 0.831 |
| dense | 0.855 | 0.880 | **0.917** |
| hybrid (RRF) | 0.866 | 0.920 | 0.910 |
| hybrid (convex) | 0.852 | 0.900 | 0.911 |
| hybrid + local MiniLM rerank | 0.896 | 0.920 | 0.911 |
| hybrid + Cohere rerank | **0.925** | **0.980** | 0.911 |

- **BM25 wins** on exact identifiers and literal attributes: partial model numbers (dense blurs
  one-character siblings like TR-675/TR-670) and attribute values such as `4k`, `27in`, `queen`.
- **Dense wins** on held-out synonyms (BM25 Recall@50 0.17 vs 0.66), British spellings (0.48 vs 0.97
  NDCG) and semantic paraphrases.
- **RRF fusion** gives the best un-reranked system at ~1 ms extra. It can dilute dense on
  spelling variants, where BM25 adds noise.
- **Reranking is the biggest gain** (+0.044 local, +0.073 Cohere over its input), but it can't fix
  recall: semantic/synonym Recall@50 ≈ 0.65 is the real ceiling. Local reranking costs ≈ 0.6 s.
- **Zero-result detection:** both rerankers catch all no-match queries, but the local threshold
  also rejects 24% of real queries (Cohere: 4%).
- **Honest reversal:** convex fusion won on dev (+0.019) but lost to RRF on test. A gain that small
  on ~50 queries is noise, and RRF is the safer default.

## Known limitations

- **Synthetic catalog** (1,500 products, 20 fictional brands) and a 121-query golden set:
  numbers are directional, per-type slices are small (8–16 queries), and labels come from rules.
- **Local Qdrant** is brute-force (payload indexes are ignored) and holds a file lock, so the CLI and
  the API can't use the same `indexes/` at the same time.
- **CPU reranking is slow**: the MiniLM cross-encoder takes ~0.6–1.1 s for 25 candidates here.
- **Rerankers can only reorder what retrieval found**: if no relevant product is in the top 25
  fused candidates, reranking cannot help (see the coffee-mug example in docs/EVALUATION.md).
- SKUs are indexed for BM25, so brand codes collide with words (`OAK` = Oakhaven vs "oak").
- Filters come only from explicit parameters; "under $50" in the query text is not parsed.

## Next steps

- **Text-based filter extraction** ("wireless keyboard under 50" → `max_price=50`).
- **Query routing**: send SKU/model-number-like queries to BM25-heavy fusion and natural-language
  queries to dense-heavy fusion, instead of one fusion for all.
- **Qdrant native sparse vectors** (BM25/SPLADE) as an alternative to rank_bm25, so both
  retrievers live in one engine with server-side filtering.
- **Larger catalogs** and a server Qdrant (payload indexes, concurrency), plus GPU or smaller
  rerankers to bring reranking latency down.
- Server Qdrant + a thread-safe query cache so the API can serve concurrent requests (the
  demo serializes searches with a lock).
