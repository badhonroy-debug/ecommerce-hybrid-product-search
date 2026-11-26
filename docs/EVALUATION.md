# Evaluation

How well does each part of the pipeline work, per kind of query? This file answers the project's
learning goal with measured numbers: when BM25 wins, when dense search wins, what RRF fusion adds,
and how much reranking adds (or doesn't).

## Method

- **Golden set:** 121 queries frozen as git tag `golden-v1` (docs/DECISIONS.md D-017): 63 dev / 58
  test, 11 query types, labels graded 2 (ideal) / 1 (acceptable). About half generated from catalog
  data, half hand-written as paraphrases; synonym words are held out of the catalog text (D-013).
- **Metrics** (shopsearch/evaluation/metrics.py): Hit@1, Hit@5, MRR@10, NDCG@10 with graded gains
  (2^grade − 1), and Recall@50 for candidate generation. Any grade ≥ 1 counts as relevant for
  Hit/MRR/Recall. Every run asks for the top 50, so Recall@50 measures each retriever and the
  fused list, and the other metrics use the top 10. "Overall" averages over the answerable queries;
  zero-result types are scored separately.
- **Zero-result queries** (`zero_result`, `zero_result_hard`) are scored only for rerank modes: a
  query counts as correctly answered "nothing" if the top hit's rerank score falls below a threshold
  tuned on dev, **separately for each reranker** (MiniLM logits vs Cohere 0–1 scores; D-007). The
  same threshold is reported against answerable queries as a false-abstain rate.
- **Split discipline** (D-008): every ablation and every tuned value (knobs, thresholds) comes from
  the **dev** split. The **test** split is run once with the frozen final configuration
  (`docs/eval/final_config.json`). The command refuses to run test without it, or if the catalog or
  golden files changed since.
- **Selection rule:** one knob at a time against the defaults. A knob changes only if its deciding
  run's dev NDCG@10 improves by more than 0.005. There is no joint search over knob combinations.
- **Cohere:** trial key, throttled to 9 calls/min with long backoff, every result cached on disk.
  The reports count any query that fell back to the fused order instead of being reranked. Cohere's
  rerank-stage latency includes the throttle waits, and is ≈ 0 when served from the cache, so it is
  *not* a fair latency number (see the latency table notes).
- **Reproduce:** `uv run shopsearch eval --split dev --compare`, then
  `uv run shopsearch eval --split test`. Tables below are regenerated with
  `uv run shopsearch eval --report`.

## Results

The tables between the markers are generated from `docs/eval/*.json`; the analysis after them is
written by hand.

<!-- BEGIN GENERATED (shopsearch eval --report) -->

### Shipped defaults on the test split (post-hoc, D-029)

What users get with no overrides (the `.env.example` defaults). Run *after* the frozen final-config test run below, only to describe the shipped system; nothing was chosen from it. Reproduce: `uv run shopsearch eval --split test --config shipped`.
Created 2026-11-26T14:32:45+00:00; settings `{'embedding_model': 'BAAI/bge-small-en-v1.5', 'local_rerank_model': 'Xenova/ms-marco-MiniLM-L-6-v2', 'cohere_rerank_model': 'rerank-v5.0-pro', 'candidates_per_retriever': 50, 'rrf_k': 60, 'rerank_candidates': 25, 'bm25_k1': 1.5, 'bm25_b': 0.75, 'bm25_title_boost': 2, 'bm25_brand_boost': 2, 'bm25_stemming': False, 'embed_query_prefix': 'Represent this sentence for searching relevant passages: ', 'rerank_max_doc_tokens': 256, 'fusion_method': 'rrf', 'abstain_mode': 'flag', 'parse_query_filters': True, 'query_expansion': 'off', 'query_expansion_model': 'claude-sonnet-5-5', 'query_expansion_n': 3}`.

### Shipped defaults: overall (answerable queries)

| run | config | hit@1 | hit@5 | mrr@10 | ndcg@10 | recall@50 | ndcg@10 95% CI |
|---|---|---|---|---|---|---|---|
| bm25 | stemming off | 0.840 | 0.860 | 0.848 | 0.772 | 0.829 | 0.668 to 0.866 |
| dense | - | 0.880 | 0.940 | 0.910 | 0.855 | 0.917 | 0.776 to 0.923 |
| hybrid_rrf | rrf, stemming off | 0.920 | 0.940 | 0.932 | 0.863 | 0.909 | 0.791 to 0.931 |
| hybrid_convex | convex, stemming off | 0.900 | 0.940 | 0.917 | 0.856 | 0.910 | 0.777 to 0.928 |
| hybrid_rerank_local | rrf, stemming off | 0.940 | 0.960 | 0.947 | 0.901 | 0.909 | 0.837 to 0.958 |
| hybrid_rerank_cohere | rrf, stemming off | 0.960 | **0.980** | 0.967 | 0.926 | 0.909 | 0.868 to 0.975 |
| hybrid_rrf+multi_query | rrf, stemming off, expansion multi_query | **0.980** | **0.980** | **0.980** | 0.934 | **0.949** | 0.883 to 0.972 |
| hybrid_rerank_local+multi_query | rrf, stemming off, expansion multi_query | 0.940 | 0.960 | 0.950 | 0.920 | **0.949** | 0.857 to 0.971 |
| hybrid_rerank_cohere+multi_query | rrf, stemming off, expansion multi_query | **0.980** | **0.980** | **0.980** | **0.954** | **0.949** | 0.904 to 0.989 |

### Shipped defaults: is the difference real? (NDCG@10, paired bootstrap over queries)

| difference (ndcg@10) | mean | 95% CI (paired bootstrap) | significant? |
|---|---|---|---|
| hybrid_rrf minus dense | +0.009 | -0.038 to +0.052 | no (within noise) |
| hybrid_rrf minus bm25 | +0.092 | +0.036 to +0.158 | yes |
| hybrid_rrf minus hybrid_convex | +0.008 | -0.011 to +0.031 | no (within noise) |
| hybrid_rerank_local minus hybrid_rrf | +0.038 | +0.007 to +0.073 | yes |
| hybrid_rerank_cohere minus hybrid_rrf | +0.063 | +0.027 to +0.106 | yes |
| hybrid_rerank_cohere minus hybrid_rerank_local | +0.025 | -0.000 to +0.054 | no (within noise) |
| hybrid_rrf+multi_query minus hybrid_rrf | +0.071 | -0.012 to +0.151 | no (within noise) |
| hybrid_rerank_local+multi_query minus hybrid_rerank_local | +0.019 | -0.037 to +0.067 | no (within noise) |
| hybrid_rerank_cohere+multi_query minus hybrid_rerank_cohere | +0.028 | -0.032 to +0.084 | no (within noise) |

### Shipped defaults: NDCG@10 per query type (main result)

| query type | bm25 | dense | hybrid_rrf | hybrid_convex | hybrid_rerank_local | hybrid_rerank_cohere | hybrid_rrf+multi_query | hybrid_rerank_local+multi_query | hybrid_rerank_cohere+multi_query |
|---|---|---|---|---|---|---|---|---|---|
| exact_sku (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| partial_model (n=6) | **1.000** | 0.938 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| brand_category (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.954 | **1.000** | **1.000** |
| semantic (n=8) | 0.503 | 0.680 | 0.645 | 0.577 | 0.667 | 0.752 | **0.946** | 0.807 | 0.919 |
| attribute (n=5) | 0.917 | 0.823 | 0.931 | 0.924 | 0.932 | **0.951** | 0.933 | 0.932 | 0.944 |
| filtered (n=5) | **1.000** | 0.942 | 0.974 | **1.000** | **1.000** | **1.000** | 0.987 | **1.000** | **1.000** |
| typo (n=7) | 0.883 | 0.884 | 0.991 | 0.988 | 0.960 | **1.000** | 0.769 | 0.828 | 0.857 |
| spelling_variant (n=4) | 0.489 | 0.969 | 0.695 | 0.715 | **1.000** | **1.000** | 0.945 | 0.989 | 0.989 |
| synonym (n=5) | 0.166 | 0.552 | 0.552 | 0.552 | 0.670 | 0.707 | 0.920 | 0.825 | **0.938** |
| **all answerable** | 0.772 | 0.855 | 0.863 | 0.856 | 0.901 | 0.926 | 0.934 | 0.920 | **0.954** |

### Shipped defaults: Recall@50 per query type (candidate generation)

| query type | bm25 | dense | hybrid_rrf | hybrid_convex | hybrid_rerank_local | hybrid_rerank_cohere | hybrid_rrf+multi_query | hybrid_rerank_local+multi_query | hybrid_rerank_cohere+multi_query |
|---|---|---|---|---|---|---|---|---|---|
| exact_sku (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| partial_model (n=6) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| brand_category (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| semantic (n=8) | 0.450 | 0.708 | 0.643 | 0.649 | 0.643 | 0.643 | **0.871** | **0.871** | **0.871** |
| attribute (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| filtered (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| typo (n=7) | **1.000** | 0.983 | **1.000** | **1.000** | **1.000** | **1.000** | 0.903 | 0.903 | 0.903 |
| spelling_variant (n=4) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| synonym (n=5) | 0.169 | 0.662 | 0.662 | 0.662 | 0.662 | 0.662 | **0.833** | **0.833** | **0.833** |
| **all answerable** | 0.829 | 0.917 | 0.909 | 0.910 | 0.909 | 0.909 | **0.949** | **0.949** | **0.949** |

### Shipped defaults: zero-result queries (rerank modes only, D-007)

| run | threshold (dev) | zero_result acc | zero_result_hard acc | false-abstain rate |
|---|---|---|---|---|
| bm25 | n/a | n/a | n/a | n/a |
| dense | n/a | n/a | n/a | n/a |
| hybrid_rrf | n/a | n/a | n/a | n/a |
| hybrid_convex | n/a | n/a | n/a | n/a |
| hybrid_rerank_local | -1.5592 | 1.000 | 1.000 | 0.240 |
| hybrid_rerank_cohere | 0.1269 | 1.000 | 1.000 | 0.040 |
| hybrid_rrf+multi_query | n/a | n/a | n/a | n/a |
| hybrid_rerank_local+multi_query | -1.5592 | 1.000 | 0.750 | 0.240 |
| hybrid_rerank_cohere+multi_query | 0.1269 | 1.000 | 1.000 | 0.040 |

### Configuration used for the test split

- Final overrides chosen on dev: `{'fusion_method': 'convex', 'bm25_stemming': True}`
- Zero-result thresholds (tuned on dev): `{'local': -1.5592373609542847, 'cohere': 0.126915615}`
- Catalog sha256 `de86d5ce0d90…`, golden sha256 `229e2aabcc58…`, created 2026-11-20T10:08:17+00:00
- Versions: `{'rank-bm25': '0.2.2', 'fastembed': '0.9.1', 'qdrant-client': '1.20.0', 'cohere': '7.3.2', 'onnxruntime': '1.32.0'}`
- Settings: `{'embedding_model': 'BAAI/bge-small-en-v1.5', 'local_rerank_model': 'Xenova/ms-marco-MiniLM-L-6-v2', 'cohere_rerank_model': 'rerank-v5.0-pro', 'candidates_per_retriever': 50, 'rrf_k': 60, 'rerank_candidates': 25, 'bm25_k1': 1.5, 'bm25_b': 0.75, 'bm25_title_boost': 2, 'bm25_brand_boost': 2, 'bm25_stemming': False, 'embed_query_prefix': 'Represent this sentence for searching relevant passages: ', 'rerank_max_doc_tokens': 256}`
- Cohere API calls during this run: 53 (others came from the disk cache)
- Queries not reranked (fallback to fused order): none
- Reproduce: `uv run shopsearch eval --split test` (reads final_config.json).

### Test split (final config): overall (answerable queries)

| run | config | hit@1 | hit@5 | mrr@10 | ndcg@10 | recall@50 | ndcg@10 95% CI |
|---|---|---|---|---|---|---|---|
| bm25 | stemming on | 0.840 | 0.860 | 0.848 | 0.771 | 0.831 | 0.667 to 0.866 |
| dense | - | 0.880 | 0.940 | 0.910 | 0.855 | **0.917** | 0.776 to 0.923 |
| hybrid_rrf | rrf, stemming on | 0.920 | 0.940 | 0.932 | 0.866 | 0.910 | 0.794 to 0.931 |
| hybrid_convex | convex, stemming on | 0.900 | 0.920 | 0.913 | 0.852 | 0.911 | 0.774 to 0.926 |
| hybrid_rerank_local | convex, stemming on | 0.920 | 0.940 | 0.929 | 0.896 | 0.911 | 0.824 to 0.958 |
| hybrid_rerank_cohere | convex, stemming on | **0.980** | **1.000** | **0.987** | **0.925** | 0.911 | 0.869 to 0.972 |

### Test split (final config): is the difference real? (NDCG@10, paired bootstrap over queries)

| difference (ndcg@10) | mean | 95% CI (paired bootstrap) | significant? |
|---|---|---|---|
| hybrid_rrf minus hybrid_convex | +0.015 | -0.009 to +0.046 | no (within noise) |
| hybrid_rrf minus dense | +0.012 | -0.037 to +0.060 | no (within noise) |
| hybrid_rrf minus bm25 | +0.096 | +0.037 to +0.163 | yes |
| hybrid_rerank_local minus hybrid_convex | +0.045 | +0.013 to +0.082 | yes |
| hybrid_rerank_cohere minus hybrid_convex | +0.073 | +0.035 to +0.117 | yes |
| hybrid_rerank_cohere minus hybrid_rerank_local | +0.028 | +0.003 to +0.057 | yes |

### Test split (final config): NDCG@10 per query type (main result)

| query type | bm25 | dense | hybrid_rrf | hybrid_convex | hybrid_rerank_local | hybrid_rerank_cohere |
|---|---|---|---|---|---|---|
| exact_sku (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| partial_model (n=6) | **1.000** | 0.938 | **1.000** | **1.000** | **1.000** | **1.000** |
| brand_category (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| semantic (n=8) | 0.503 | 0.680 | 0.670 | 0.556 | 0.634 | **0.756** |
| attribute (n=5) | 0.917 | 0.823 | 0.925 | 0.925 | 0.932 | **0.944** |
| filtered (n=5) | **1.000** | 0.942 | 0.974 | **1.000** | **1.000** | **1.000** |
| typo (n=7) | 0.883 | 0.884 | 0.991 | 0.979 | 0.971 | **1.000** |
| spelling_variant (n=4) | 0.481 | 0.969 | 0.693 | 0.726 | **0.986** | **0.986** |
| synonym (n=5) | 0.166 | 0.552 | 0.552 | 0.552 | 0.670 | **0.707** |
| **all answerable** | 0.771 | 0.855 | 0.866 | 0.852 | 0.896 | **0.925** |

### Test split (final config): Recall@50 per query type (candidate generation)

| query type | bm25 | dense | hybrid_rrf | hybrid_convex | hybrid_rerank_local | hybrid_rerank_cohere |
|---|---|---|---|---|---|---|
| exact_sku (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| partial_model (n=6) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| brand_category (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| semantic (n=8) | 0.460 | **0.708** | 0.650 | 0.653 | 0.653 | 0.653 |
| attribute (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| filtered (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| typo (n=7) | **1.000** | 0.983 | **1.000** | **1.000** | **1.000** | **1.000** |
| spelling_variant (n=4) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| synonym (n=5) | 0.169 | **0.662** | **0.662** | **0.662** | **0.662** | **0.662** |
| **all answerable** | 0.831 | **0.917** | 0.910 | 0.911 | 0.911 | 0.911 |

### Test split (final config): zero-result queries (rerank modes only, D-007)

| run | threshold (dev) | zero_result acc | zero_result_hard acc | false-abstain rate |
|---|---|---|---|---|
| bm25 | n/a | n/a | n/a | n/a |
| dense | n/a | n/a | n/a | n/a |
| hybrid_rrf | n/a | n/a | n/a | n/a |
| hybrid_convex | n/a | n/a | n/a | n/a |
| hybrid_rerank_local | -1.5592 | 1.000 | 1.000 | 0.240 |
| hybrid_rerank_cohere | 0.1269 | 1.000 | 1.000 | 0.040 |

### Test split (final config): Hit@1 per query type

| query type | bm25 | dense | hybrid_rrf | hybrid_convex | hybrid_rerank_local | hybrid_rerank_cohere |
|---|---|---|---|---|---|---|
| exact_sku (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| partial_model (n=6) | **1.000** | 0.833 | **1.000** | **1.000** | **1.000** | **1.000** |
| brand_category (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| semantic (n=8) | 0.625 | 0.750 | 0.750 | 0.625 | 0.750 | **1.000** |
| attribute (n=5) | **1.000** | 0.800 | **1.000** | **1.000** | **1.000** | **1.000** |
| filtered (n=5) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| typo (n=7) | 0.857 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| spelling_variant (n=4) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| synonym (n=5) | 0.200 | 0.600 | 0.600 | 0.600 | 0.600 | **0.800** |
| **all answerable** | 0.840 | 0.880 | 0.920 | 0.900 | 0.920 | **0.980** |

### Test split (final config): latency per stage (p50 / p95 ms)

| run (p50 / p95 ms) | embed | dense | bm25 | fusion | rerank | total |
|---|---|---|---|---|---|---|
| bm25 | - | - | 0.3 / 0.7 | - | - | 0.5 / 0.9 |
| dense | 33.6 / 47.0 | 10.5 / 61.4 | - | - | - | 45.6 / 96.4 |
| hybrid_rrf | 0.0 / 0.0 | 9.8 / 56.4 | 0.6 / 3.0 | 0.5 / 2.0 | - | 11.5 / 53.7 |
| hybrid_convex | 0.0 / 0.0 | 5.9 / 30.7 | 0.5 / 1.3 | 0.4 / 0.6 | - | 7.4 / 31.5 |
| hybrid_rerank_local | 0.0 / 0.0 | 11.8 / 65.0 | 0.6 / 3.0 | 0.5 / 2.5 | 578.6 / 700.4 | 591.4 / 701.5 |
| hybrid_rerank_cohere | 0.0 / 0.0 | 4.8 / 29.6 | 0.4 / 1.2 | 0.3 / 0.4 | 6659.1 / 6753.5 | 6663.7 / 6755.3 |

### Probe set (data/probe_queries.yaml, D-028; held out, never tuned on)

30 zero-result probes (15 hard), 6 negation, 6 price-in-text. *Weak* = best rerank score below the dev threshold; *price ok@5* = share of the top 5 meeting the price/stock constraint. Reproduce: `uv run shopsearch eval --probes`.

| run | zero weak | zero clear weak | zero hard weak | answerable weak | negation ndcg@10 | price ndcg@10 | price ok@5 |
|---|---|---|---|---|---|---|---|
| hybrid_rerank_local | 0.833 | 1.000 | 0.667 | 0.083 | 0.330 | 1.000 | 1.000 |
| hybrid_rerank_cohere | 0.900 | 1.000 | 0.800 | 0.000 | 0.552 | 1.000 | 1.000 |
| hybrid_rrf | n/a | n/a | n/a | n/a | 0.277 | 1.000 | 1.000 |
| hybrid_rerank_local [parse_query_filters=False] | 0.833 | 1.000 | 0.667 | 0.083 | 0.330 | 0.499 | 0.467 |
| hybrid_rerank_local+multi_query | 0.833 | 1.000 | 0.667 | 0.083 | 0.500 | 1.000 | 1.000 |

### Dev split: LLM query expansion study (D-025)

Model `claude-sonnet-5-5`, 3 paraphrases. Decided on `hybrid_rrf`: **chose `multi_query`** (dev ndcg@10 +0.0274 over off). Guard (NDCG@10 change vs off): multi_query: exact_sku +0.000, partial_model +0.000; hyde: exact_sku +0.000, partial_model +0.000; both: exact_sku +0.000, partial_model +0.000.
Reproduce: `uv run shopsearch eval --split dev --expansion` (cached answers are free).

| dev run | ndcg@10 | recall@50 | semantic ndcg | synonym ndcg | semantic R@50 | synonym R@50 | exact_sku ndcg | partial_model ndcg | API calls |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_rrf [query_expansion='off'] | 0.890 | 0.939 | 0.713 | 0.844 | 0.723 | 0.870 | 1.000 | 0.893 | 0 |
| hybrid_rrf [query_expansion='multi_query'] | 0.918 | 0.974 | 0.908 | 0.868 | 0.937 | 0.895 | 1.000 | 0.893 | 48 |
| hybrid_rrf [query_expansion='hyde'] | 0.917 | 0.958 | 0.777 | 0.972 | 0.857 | 0.864 | 1.000 | 0.893 | 0 |
| hybrid_rrf [query_expansion='both'] | 0.914 | 0.974 | 0.893 | 0.873 | 0.937 | 0.894 | 1.000 | 0.893 | 0 |
| hybrid_rerank_local [query_expansion='off'] | 0.919 | 0.939 | 0.747 | 0.833 | 0.723 | 0.870 | 1.000 | 0.917 | 0 |
| hybrid_rerank_local [query_expansion='multi_query'] | 0.948 | 0.974 | 0.854 | 0.959 | 0.937 | 0.895 | 1.000 | 0.917 | 0 |
| hybrid_rerank_local [query_expansion='hyde'] | 0.929 | 0.958 | 0.755 | 0.892 | 0.857 | 0.864 | 1.000 | 0.917 | 0 |
| hybrid_rerank_local [query_expansion='both'] | 0.951 | 0.974 | 0.854 | 0.982 | 0.937 | 0.894 | 1.000 | 0.917 | 0 |

### Dev split: knob decisions (one at a time)

Rule: one knob at a time against the defaults; a knob changes only if its deciding run's dev ndcg@10 improves by more than 0.005.

| knob | default | default dev ndcg@10 | alternatives (dev ndcg@10) | chosen | why |
|---|---|---|---|---|---|
| `fusion_method` | 'rrf' | 0.8904 | 'convex': 0.9091 | **'convex'** | dev ndcg@10 +0.0187 over the default |
| `bm25_stemming` | False | 0.8904 | True: 0.8958 | **True** | dev ndcg@10 +0.0054 over the default |
| `bm25_boosts` | [2, 2] | 0.8904 | (1, 1): 0.8918 | **[2, 2]** | no alternative beats the default by > 0.005 (best +0.0014) |
| `rrf_k` | 60 | 0.8904 | 20: 0.8893, 100: 0.8899 | **60** | no alternative beats the default by > 0.005 (best -0.0005) |
| `embed_query_prefix` | 'Represent this sentence for searching relevant passages: ' | 0.8904 | '': 0.8852 | **'Represent this sentence for searching relevant passages: '** | no alternative beats the default by > 0.005 (best -0.0052) |
| `rerank_candidates` | 25 | 0.9194 | 10: 0.9086, 50: 0.9214 | **25** | no alternative beats the default by > 0.005 (best +0.0020) |
| `cohere_doc_format` | 'text' | 0.9435 | 'yaml': 0.9467 | **'text'** | no alternative beats the default by > 0.005 (best +0.0032) |

### Dev split: every run

| dev run | ndcg@10 | hit@1 | recall@50 |
|---|---|---|---|
| bm25 | 0.794 | 0.836 | 0.854 |
| dense | 0.862 | 0.873 | 0.936 |
| hybrid_rrf | 0.890 | 0.909 | 0.939 |
| hybrid_convex | 0.909 | 0.945 | 0.940 |
| hybrid_rerank_local | 0.919 | 0.945 | 0.939 |
| hybrid_rerank_cohere | 0.944 | 0.982 | 0.939 |
| hybrid_rrf [bm25_stemming=True] | 0.896 | 0.909 | 0.939 |
| bm25 [bm25_stemming=True] | 0.801 | 0.836 | 0.857 |
| hybrid_rrf [bm25_boosts=(1, 1)] | 0.892 | 0.927 | 0.939 |
| bm25 [bm25_boosts=(1, 1)] | 0.800 | 0.855 | 0.860 |
| hybrid_rrf [rrf_k=20] | 0.889 | 0.927 | 0.939 |
| hybrid_rrf [rrf_k=100] | 0.890 | 0.909 | 0.939 |
| hybrid_rrf [embed_query_prefix=''] | 0.885 | 0.909 | 0.934 |
| dense [embed_query_prefix=''] | 0.866 | 0.891 | 0.930 |
| hybrid_rerank_local [rerank_candidates=10] | 0.909 | 0.945 | 0.939 |
| hybrid_rerank_local [rerank_candidates=50] | 0.921 | 0.945 | 0.939 |
| hybrid_rerank_cohere [cohere_doc_format='yaml'] | 0.947 | 0.982 | 0.939 |

### Dev split: NDCG@10 per query type (default configuration)

| query type | bm25 | dense | hybrid_rrf | hybrid_convex | hybrid_rerank_local | hybrid_rerank_cohere |
|---|---|---|---|---|---|---|
| exact_sku (n=6) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| partial_model (n=6) | **1.000** | 0.737 | 0.893 | **1.000** | 0.917 | **1.000** |
| brand_category (n=6) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| semantic (n=8) | 0.508 | 0.737 | 0.713 | 0.698 | 0.747 | **0.788** |
| attribute (n=6) | 0.872 | 0.795 | 0.820 | 0.863 | 0.870 | **0.875** |
| filtered (n=6) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| typo (n=7) | 0.869 | 0.754 | 0.855 | 0.882 | **0.981** | **0.981** |
| spelling_variant (n=4) | 0.693 | **1.000** | 0.984 | **1.000** | **1.000** | **1.000** |
| synonym (n=6) | 0.255 | 0.844 | 0.844 | 0.844 | 0.833 | **0.912** |
| **all answerable** | 0.794 | 0.862 | 0.890 | 0.909 | 0.919 | **0.944** |

<!-- END GENERATED -->

## Analysis

All numbers below are from the **test** split (58 queries, 50 answerable) unless marked dev.
Per-type slices hold 4–8 queries, so one query moves a cell by 0.12–0.25. Read per-type
differences under ~0.1 as noise, and the overall rows as the reliable signal.

### 1. When BM25 wins

- **Exact identifiers.** BM25 matches the best mode on `exact_sku` (the fast path makes every
  mode 1.000), `partial_model` (1.000), `brand_category` (1.000) and `filtered` (1.000).
  Dense **loses on partial model numbers** (0.938 NDCG, 0.833 Hit@1): it blurs one-character
  siblings, e.g. on dev "om-730 laptop stands" puts OM-733 next to OM-730, and in phase 4
  "tr675 smartwatches" ranked TR-670 above TR-675.
- **Attribute queries** ("27 inch 4k monitor"-style): BM25 0.917 vs dense 0.823. Attribute values
  are literal tokens (`4k`, `27in`, `queen`, `sulfate-free`) that BM25 matches exactly.
- BM25 is also by far the cheapest stage (p50 0.5 ms vs ≈ 46 ms for a dense query).

### 2. When dense wins

- **Synonyms** (held out of the catalog text by design, D-013): BM25 0.166 NDCG / 0.169 Recall@50
  vs dense 0.552 / 0.662. BM25 can only match the rest of the phrase ("for jogging", "spf 50"), so
  it is close to useless here, which is exactly what the held-out design was meant to show.
- **Spelling variants** (British forms that appear in zero catalog documents): BM25 0.481 vs
  dense 0.969. Subword tokenization makes "grey"/"gray" or "aluminium"/"aluminum" close in
  embedding space; lexically they share nothing.
- **Semantic paraphrases**: BM25 0.503 vs dense 0.680 NDCG, and dense has the best
  **Recall@50 of any mode** overall (0.917).

### 3. What fusion adds, and what it costs

- **RRF beats both retrievers overall**: 0.866 NDCG / 0.920 Hit@1 vs dense 0.855 / 0.880 and BM25
  0.771 / 0.840. It inherits BM25's exact-identifier wins (partial_model back to 1.000) and dense's
  typo robustness (typo 0.991 vs 0.883 / 0.884 alone).
- **But fusion can dilute a clearly better retriever.** On `spelling_variant` RRF drops to 0.693
  (dense alone: 0.969) because BM25 contributes confident-looking but wrong matches on the other
  words of the query. On `semantic`, RRF (0.670) is slightly below dense (0.680). Fused Recall@50
  (0.910) is also a little below dense alone (0.917): the top 50 of the merged list pushes out
  some dense-only hits.
- **Convex vs RRF: the dev decision did not hold up on test.** Dev chose convex fusion
  (+0.019 NDCG@10). On test, convex is *worse* than RRF (0.852 vs 0.866) and even below dense alone.
  The per-type tables show why. On dev, convex's gain came almost entirely from `partial_model`,
  where dev RRF happened to score 0.893 and convex 1.000. On test, RRF already scores 1.000 there,
  so nothing offsets convex's loss on `semantic` (0.556 vs 0.670 on test; 0.698 vs 0.713 on dev).
  Min-max normalization always gives the top BM25 hit a normalized score of 1.0, even when that
  hit is a weak lexical match, which is the scale problem RRF avoids (the outlier unit test
  in tests/unit/test_fusion.py shows the same mechanism). We **did not change the configuration
  after seeing test**. The honest conclusion is that a one-knob dev gain of 0.019 on ~50 queries
  is within noise, and RRF is the safer default.

### 4. How much reranking adds

Both rerank runs rerank the top 25 of the **final** fusion (convex), so their gains are measured
against `hybrid_convex` (0.852 NDCG / 0.900 Hit@1):

| | NDCG@10 | Δ vs its input | Hit@1 | MRR@10 |
|---|---|---|---|---|
| hybrid_convex (input) | 0.852 | | 0.900 | 0.913 |
| + local MiniLM | 0.896 | **+0.044** | 0.920 | 0.929 |
| + Cohere rerank-v5.0-pro | **0.925** | **+0.073** | **0.980** | **0.987** |

- **Cohere is the best system overall** and on every query type, with Hit@5 = 1.000. Its biggest
  gains are on `semantic` (0.556 → 0.756) and `synonym` (0.552 → 0.707). The local cross-encoder
  recovers most of the `spelling_variant` loss (0.726 → 0.986) and helps `synonym` (→ 0.670),
  but adds little on `semantic` (→ 0.634).
- **Reranking cannot fix recall.** Recall@50 is identical before and after reranking (0.911): a
  reranker only reorders what retrieval found. The hard ceiling is `semantic` (Recall@50 0.653)
  and `synonym` (0.662). The dev example "something to keep coffee hot all morning" has no
  insulated travel mug in the top 25 candidates at all (dense ranks them 35–47), so neither
  reranker can promote one. The phase 6 hand check showed both rerankers agreeing on coffee
  makers.
- **More rerank candidates barely help** (dev): 10 → 0.909, 25 → 0.919, 50 → 0.921 NDCG, while
  local latency scales with the candidate count. 25 stays the default.
- **Negation is a shared blind spot**: "work on my feet instead of sitting all day" (dev) returns
  office chairs in every mode, Cohere included. Every model keys on "sitting all day".

### 5. Zero-result queries

With thresholds tuned on dev (local −1.56 on MiniLM logits, Cohere 0.127 on 0..1 scores), **both
rerankers flag every test `zero_result` and `zero_result_hard` query** (accuracy 1.000). The
difference is the cost on real queries: the local threshold also "abstains" on **24%** of
answerable test queries, while Cohere does so on **4%**. Cohere's scores separate "relevant" from
"nothing relevant" much more cleanly. A production abstain/"no results" decision would need
Cohere-like calibration, or a per-query-type threshold with more data. The zero-result sets are
small (4 and 4 test queries).

### 6. Latency (test run, this CPU)

- bm25 ≈ 0.5 ms; dense ≈ 46 ms p50 (embedding ≈ 34 ms when not cached); hybrid ≈ 7–12 ms
  **because the query embedding was already in the LRU cache** from the dense run (embed = 0.0).
  An uncached hybrid query costs about the dense time plus ≈ 2 ms.
- **local rerank ≈ 580 ms p50 / 700 ms p95** for 25 candidates: reranking dominates end-to-end
  latency by ~50×.
- **Cohere's 6.66 s is the throttle, not Cohere**: the eval throttle spaces calls 6.7 s apart for
  the trial key, and the wait happens inside `rerank()`. In phase 6 an uncached Cohere call took
  ≈ 1.2 s end to end, and cached calls ≈ 0 ms.

### 7. Bottom line

- **Neither retriever alone is enough**: BM25 owns identifiers and literal attributes, dense owns
  synonyms, spelling variants and paraphrases. **RRF fusion** combines them for the best
  un-reranked system (+0.011 NDCG / +0.04 Hit@1 over dense, +0.095 / +0.08 over BM25) at ~1 ms of
  extra cost.
- **Reranking is the largest single gain** (+0.044 local, +0.073 Cohere over its input), and Cohere
  gets 98% Hit@1, but it costs 0.6 s locally or an API call, and it is capped by retrieval recall.
- **The weakest spot is candidate recall on semantic and synonym queries** (≈ 0.65 Recall@50).
  The next improvements are in retrieval (better embeddings, query rewriting, larger candidate
  pools for natural-language queries), not in reranking.
- **Method lesson:** a dev-selected fusion knob (convex) reversed on test. With ~50 answerable
  queries per split, gains under ~0.02 NDCG should not be trusted, and the simpler, scale-robust
  default (RRF) is preferable.

### 8. After the week-3 review (2026-11-26)

**The shipped default now has its own end-to-end rows** (D-029; tables "Shipped defaults" above,
post-hoc, nothing tuned on them). The earlier rerank rows sat on convex + stemming, which the
API/demo do not ship. With the shipped RRF + stemming off:

| run | config | NDCG@10 | 95% CI | Hit@1 |
|---|---|---|---|---|
| hybrid_rrf | rrf, stemming off | 0.863 | 0.791 to 0.931 | 0.920 |
| + local MiniLM | rrf, stemming off | 0.901 | 0.837 to 0.958 | 0.940 |
| + Cohere | rrf, stemming off | 0.926 | 0.868 to 0.975 | 0.960 |

- The rerank gains hold on the shipped input: **+0.038 local and +0.063 Cohere over RRF**, both
  with paired-bootstrap CIs above zero. They are a little smaller than the +0.044 / +0.073 measured
  over convex, because RRF is the stronger input.
- **Cohere vs local (+0.025) is not significant** on the shipped config (CI −0.000 to +0.054); on
  the final config it just was (+0.003 to +0.057). With 50 answerable queries, read it as "Cohere is
  probably a bit better", not as a measured gap.
- **RRF vs convex is within noise either way** (+0.015 on the final config, +0.008 on the shipped
  one, both CIs crossing zero). This confirms the reading of §3: the dev-selected convex "win"
  (+0.019) was never a real difference.
- **Hybrid vs dense is within noise overall** (+0.009, CI −0.038 to +0.052); hybrid's value is that
  it never collapses on a type (dense loses partial model numbers, BM25 loses synonyms and spelling
  variants), not a large mean gain.
- Recall@50 is identical before and after reranking (0.909): reranking does not move the recall
  ceiling the review pointed at. Query expansion does (next point).
- Zero-result detection on the shipped config matches the final config: both rerankers flag all 8
  test zero-result queries; the local threshold also flags 24% of answerable queries, Cohere 4%.
  That is why the service now **flags** weak matches by default instead of hiding them (D-026).

**LLM query expansion (D-025), dev study** (`eval --split dev --expansion`, model
`claude-sonnet-5-5`, 3 paraphrases, 48 Claude calls; SKU and digit queries are never expanded):

| run (dev) | off | multi_query | hyde | both |
|---|---|---|---|---|
| hybrid_rrf NDCG@10 | 0.890 | **0.918** | 0.917 | 0.914 |
| hybrid_rerank_local NDCG@10 | 0.919 | 0.948 | 0.929 | **0.951** |

- Decided on hybrid_rrf: **`multi_query`, +0.027**. multi_query and hyde are a tie (0.918 vs
  0.917); they help different types (multi_query: semantic 0.713 → 0.908; hyde: synonym 0.844 →
  0.972). The guard held: exact_sku and partial_model change by 0.000 in every mode.
- Cost: an uncached expansion adds **≈ 2.5 s p50 / 4.2 s p95** (one Claude call); cached repeats
  add nothing. The default stays `off`.

**Post-hoc check on test** (`eval --split test --config shipped`, rows `+multi_query`, nothing
selected from them; 42 Claude calls, 42 Cohere calls for the new candidate sets):

| run | NDCG@10 | 95% CI | Hit@1 | Recall@50 | semantic | synonym |
|---|---|---|---|---|---|---|
| hybrid_rrf | 0.863 | 0.791 to 0.931 | 0.920 | 0.909 | 0.645 | 0.552 |
| hybrid_rrf + multi_query | 0.934 | 0.883 to 0.972 | 0.980 | **0.949** | **0.946** | 0.920 |
| hybrid_rerank_local + multi_query | 0.920 | 0.857 to 0.971 | 0.940 | 0.949 | 0.807 | 0.825 |
| hybrid_rerank_cohere + multi_query | **0.954** | 0.904 to 0.989 | **0.980** | 0.949 | 0.919 | **0.938** |

- The dev gain carries over to test: **+0.071 on hybrid_rrf**, Recall@50 0.909 → 0.949, semantic
  0.645 → 0.946, synonym 0.552 → 0.920. This is the fix for the review's issue 1: the right
  products now reach the top 50.
- The paired-bootstrap CIs still cross zero (+0.071: −0.012 to +0.151; with Cohere +0.028: −0.032
  to +0.084): most queries do not change, so ~50 queries cannot prove it. Read it as a large gain
  on the types it targets, not as a measured overall gap.
- With expansion, the **local reranker lowers the score** (0.934 → 0.920): MiniLM reorders the
  better candidate pool worse than RRF over the paraphrase lists. Cohere still adds +0.020.
- Identifier types are unchanged (exact_sku and partial_model 1.000), as designed.
- Weak-match flagging is unchanged by expansion (the reranker scores the original query): local
  still flags 24% of answerable test queries, Cohere 4%.

**Probe set (D-028)** (`eval --probes`, 42 held-out probes, shipped config; never tuned on):

| run | zero-result flagged (30) | clear (15) | hard (15) | answerable flagged | negation NDCG | price NDCG | price ok@5 |
|---|---|---|---|---|---|---|---|
| hybrid_rerank_local | 0.833 | 1.000 | 0.667 | 0.083 | 0.330 | **1.000** | **1.000** |
| hybrid_rerank_cohere | **0.900** | 1.000 | **0.800** | **0.000** | **0.552** | 1.000 | 1.000 |
| hybrid_rrf | – | – | – | – | 0.277 | 1.000 | 1.000 |
| local, query-text filters off | 0.833 | 1.000 | 0.667 | 0.083 | 0.330 | 0.499 | 0.467 |
| local + multi_query | 0.833 | 1.000 | 0.667 | 0.083 | 0.500 | 1.000 | 1.000 |

- **Price in the query text (D-027) works:** price NDCG 0.499 → 1.000 and the top-5 results that
  meet the stated price 47% → 100% when the parser is on.
- **Abstention is weaker than the golden 1.000 suggested:** both rerankers flag every clear
  nonsense probe, but only 67% (local) / 80% (Cohere) of hard ones that share words with the
  catalog ("wireless dog-walking robot"). This supports flagging, not hiding (D-026).
- **Negation is still the weakest case** (NDCG 0.28 to 0.55). Expansion helps the local reranker
  (0.330 → 0.500) by describing what the shopper wants; nothing handles "not X" reliably.

