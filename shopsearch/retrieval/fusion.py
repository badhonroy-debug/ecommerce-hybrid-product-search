"""Fusing the BM25 and dense candidate lists (SPEC §9; docs/DECISIONS.md D-021).

* rrf:          score(d) = 1/(k + rank_bm25(d)) + 1/(k + rank_dense(d))
* weighted_rrf: score(d) = w_bm25/(k + rank_bm25(d)) + w_dense/(k + rank_dense(d))
* convex:       min-max normalize each list's raw scores to [0, 1], then
                alpha * dense + (1 - alpha) * bm25. If every score in a list is equal (including
                a one-item list), they all normalize to 1.0, since nothing ranks them apart.
Ranks start at 1. A product missing from a list contributes 0 for that list. Each product appears
once. Ties break deterministically: better individual rank (the min of its ranks), then product_id.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from shopsearch.interfaces import Candidate

FusionMethod = Literal["rrf", "weighted_rrf", "convex"]


@dataclass(frozen=True)
class FusedCandidate:
    product_id: str
    rank: int
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    bm25_score: float | None
    dense_score: float | None
    bm25_contribution: float  # this list's share of `score` (RRF term or weighted normalized score)
    dense_contribution: float

    @property
    def best_rank(self) -> int | float:
        ranks = [r for r in (self.bm25_rank, self.dense_rank) if r is not None]
        return min(ranks) if ranks else math.inf


def _by_id(candidates: Sequence[Candidate]) -> dict[str, Candidate]:
    """First occurrence wins, so a duplicated id keeps its best rank."""
    out: dict[str, Candidate] = {}
    for c in sorted(candidates, key=lambda c: c.rank):
        out.setdefault(c.product_id, c)
    return out


def _rank_fused(rows: list[FusedCandidate]) -> list[FusedCandidate]:
    ordered = sorted(rows, key=lambda r: (-r.score, r.best_rank, r.product_id))
    return [
        FusedCandidate(r.product_id, i, r.score, r.bm25_rank, r.dense_rank, r.bm25_score,
                       r.dense_score, r.bm25_contribution, r.dense_contribution)
        for i, r in enumerate(ordered, start=1)
    ]  # fmt: skip


def rrf(
    bm25: Sequence[Candidate],
    dense: Sequence[Candidate],
    *,
    k: int,
    weight_bm25: float = 1.0,
    weight_dense: float = 1.0,
) -> list[FusedCandidate]:
    if k < 1:
        raise ValueError("RRF k must be >= 1")
    lex, sem = _by_id(bm25), _by_id(dense)
    rows = []
    for pid in lex.keys() | sem.keys():
        b, d = lex.get(pid), sem.get(pid)
        bc = weight_bm25 / (k + b.rank) if b else 0.0
        dc = weight_dense / (k + d.rank) if d else 0.0
        rows.append(
            FusedCandidate(pid, 0, bc + dc, b.rank if b else None, d.rank if d else None,
                           b.score if b else None, d.score if d else None, bc, dc)
        )  # fmt: skip
    return _rank_fused(rows)


def min_max(scores: Sequence[float]) -> list[float]:
    """Scale to [0, 1]; all-equal (or single) scores become 1.0."""
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high == low:
        return [1.0] * len(scores)
    return [(s - low) / (high - low) for s in scores]


def convex(
    bm25: Sequence[Candidate], dense: Sequence[Candidate], *, alpha: float
) -> list[FusedCandidate]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    lex, sem = _by_id(bm25), _by_id(dense)
    lex_norm = dict(zip(lex, min_max([c.score for c in lex.values()]), strict=True))
    sem_norm = dict(zip(sem, min_max([c.score for c in sem.values()]), strict=True))
    rows = []
    for pid in lex.keys() | sem.keys():
        b, d = lex.get(pid), sem.get(pid)
        bc = (1 - alpha) * lex_norm[pid] if b else 0.0
        dc = alpha * sem_norm[pid] if d else 0.0
        rows.append(
            FusedCandidate(pid, 0, bc + dc, b.rank if b else None, d.rank if d else None,
                           b.score if b else None, d.score if d else None, bc, dc)
        )  # fmt: skip
    return _rank_fused(rows)


def fuse(
    method: FusionMethod,
    bm25: Sequence[Candidate],
    dense: Sequence[Candidate],
    *,
    rrf_k: int,
    weight_bm25: float = 1.0,
    weight_dense: float = 1.0,
    alpha: float = 0.5,
) -> list[FusedCandidate]:
    if method == "rrf":
        return rrf(bm25, dense, k=rrf_k)
    if method == "weighted_rrf":
        return rrf(bm25, dense, k=rrf_k, weight_bm25=weight_bm25, weight_dense=weight_dense)
    return convex(bm25, dense, alpha=alpha)


ListKind = Literal["bm25", "dense"]


def rrf_lists(
    lists: Sequence[tuple[ListKind, Sequence[Candidate]]], *, k: int
) -> list[FusedCandidate]:
    """RRF over any number of lists (LLM query expansion, D-025).

    score(d) = sum over lists of 1/(k + rank_in_list(d)). Per product, ``bm25_rank`` /
    ``dense_rank`` are its best rank over the lists of that kind and the contributions are summed
    per kind, so explanations keep their meaning. With exactly one list of each kind this equals
    ``rrf`` with unit weights.
    """
    if k < 1:
        raise ValueError("RRF k must be >= 1")
    best: dict[str, dict[ListKind, Candidate]] = {}
    contribution: dict[str, dict[ListKind, float]] = {}
    for kind, candidates in lists:
        for c in _by_id(candidates).values():
            current = best.setdefault(c.product_id, {}).get(kind)
            if current is None or c.rank < current.rank:
                best[c.product_id][kind] = c
            share = contribution.setdefault(c.product_id, {"bm25": 0.0, "dense": 0.0})
            share[kind] += 1.0 / (k + c.rank)
    rows = []
    for pid, kinds in best.items():
        b, d = kinds.get("bm25"), kinds.get("dense")
        bc, dc = contribution[pid]["bm25"], contribution[pid]["dense"]
        rows.append(
            FusedCandidate(pid, 0, bc + dc, b.rank if b else None, d.rank if d else None,
                           b.score if b else None, d.score if d else None, bc, dc)
        )  # fmt: skip
    return _rank_fused(rows)
