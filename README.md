# ShopSearch

E-commerce hybrid product search POC: BM25 (SKU/brand/model numbers) + dense semantic search
(fastembed `bge-small-en-v1.5` + local Qdrant), fused with RRF and reranked with a local
cross-encoder or Cohere Rerank. Its purpose is to **measure** when each part helps. No LLMs, no Docker.

> Work in progress: see PROGRESS.md. Architecture, demo, and findings are added in phase 7.

## Setup (Windows / PowerShell)

```powershell
uv sync
Copy-Item .env.example .env
# edit .env: set FASTEMBED_CACHE_PATH (required), optionally COHERE_API_KEY
uv run shopsearch --help
```

## Development

```powershell
make lint test     # ruff + mypy strict + offline tests (no network, no model downloads)
make test-model    # real fastembed models
make test-live     # real Cohere calls (budget: 20)
```
