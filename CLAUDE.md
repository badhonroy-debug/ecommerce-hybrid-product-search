# Working rules for this repo

- SPEC.md is the source of truth. If something in it seems wrong or conflicts, stop and
  ask instead of silently deviating. Record decisions in docs/DECISIONS.md and progress
  in PROGRESS.md.
- Work one phase at a time (SPEC.md §18). At the end of each phase: run `make lint test`,
  show the real output, update PROGRESS.md (done / deviations / open issues), commit as
  "phase N: <summary>", then STOP and wait for me.
- Never claim something works without running it. Never delete, skip, xfail, or weaken a
  test to make it pass. Never change golden queries or labels to improve metrics.
- Before using any API from rank_bm25, fastembed, qdrant-client, cohere, langchain, or
  llama-index, check the installed version's source or docstrings
  (`uv run python -c "import x; help(x.Y)"`). Do not rely on memory.
- This project makes no Anthropic/LLM calls. Do not add any.
- Use `uv add` for dependencies; never install globally. No torch, no
  sentence-transformers, no Docker.
- Model caches go to FASTEMBED_CACHE_PATH, never the system temp dir.
- Never print, log, or commit `.env` or API keys. Only `.env.example` is committed.
- Default `pytest` must make zero network calls and download no models.
- Layering: cli.py and api.py call service.py only (service.py exposes thin functions for
  generate, index, eval and stats as well as search). service.py depends on the Protocols in
  interfaces.py only. shopsearch/factory.py is the only module that constructs concrete
  retrievers, embedders and rerankers.
- I'm on Windows: use pathlib everywhere and give commands in PowerShell syntax.
- Commands: `make lint`, `make test`, `make test-model`, `make test-live`,
  `uv run shopsearch ...`.
