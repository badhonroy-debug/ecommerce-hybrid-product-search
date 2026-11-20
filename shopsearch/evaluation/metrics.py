"""Ranking metrics (SPEC §14; docs/DECISIONS.md D-023).

Conventions:
* ``ranked`` is the ordered list of returned product ids (best first).
* ``relevant`` maps product id -> grade (2 = exact/ideal, 1 = acceptable).
* Hit / MRR / Recall treat any grade >= 1 as relevant.
* NDCG uses graded gains 2^grade - 1 (grade 2 -> 3, grade 1 -> 1) and log2(rank + 1) discounts;
  the ideal ordering is all labelled products sorted by grade.
* Queries with no relevant products (zero-result types) are not scored by these metrics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def hit_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    return 1.0 if any(pid in relevant for pid in ranked[:k]) else 0.0


def mrr_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    for rank, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def _dcg(grades: Sequence[int]) -> float:
    return sum(float((1 << g) - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    ideal = _dcg(sorted(relevant.values(), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return _dcg([relevant.get(pid, 0) for pid in ranked[:k]]) / ideal


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (numpy's default), p in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


METRICS = ("hit@1", "hit@5", "mrr@10", "ndcg@10", "recall@50")


def score_query(ranked: Sequence[str], relevant: Mapping[str, int]) -> dict[str, float]:
    return {
        "hit@1": hit_at_k(ranked, relevant, 1),
        "hit@5": hit_at_k(ranked, relevant, 5),
        "mrr@10": mrr_at_k(ranked, relevant, 10),
        "ndcg@10": ndcg_at_k(ranked, relevant, 10),
        "recall@50": recall_at_k(ranked, relevant, 50),
    }
