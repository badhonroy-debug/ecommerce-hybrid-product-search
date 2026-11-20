"""Metrics with hand-computed values (SPEC §16)."""

from __future__ import annotations

import math

import pytest

from shopsearch.evaluation.metrics import (
    METRICS,
    hit_at_k,
    mean,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    score_query,
)

RANKED = ["A", "B", "C", "D"]
RELEVANT = {"B": 2, "D": 1, "E": 2}  # E is relevant but never retrieved


def test_hit() -> None:
    assert hit_at_k(RANKED, RELEVANT, 1) == 0.0
    assert hit_at_k(RANKED, RELEVANT, 2) == 1.0
    assert hit_at_k(RANKED, RELEVANT, 5) == 1.0
    assert hit_at_k([], RELEVANT, 5) == 0.0


def test_mrr() -> None:
    assert mrr_at_k(RANKED, RELEVANT, 10) == 0.5
    assert mrr_at_k(RANKED, RELEVANT, 1) == 0.0  # first relevant is beyond k
    assert mrr_at_k(["D"], RELEVANT, 10) == 1.0


def test_ndcg_hand_computed() -> None:
    # DCG = (2^2-1)/log2(3) + (2^1-1)/log2(5) = 1.89279 + 0.43068 = 2.32347
    # IDCG = 3/log2(2) + 3/log2(3) + 1/log2(4) = 3 + 1.89279 + 0.5 = 5.39279
    dcg = 3 / math.log2(3) + 1 / math.log2(5)
    idcg = 3 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, RELEVANT, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKED, RELEVANT, 10) == pytest.approx(0.43085, abs=1e-5)


def test_ndcg_perfect_and_cutoff() -> None:
    assert ndcg_at_k(["B", "E", "D"], RELEVANT, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["E", "B", "D"], RELEVANT, 10) == pytest.approx(1.0)  # equal grades swap
    assert ndcg_at_k(["D", "B", "E"], RELEVANT, 10) < 1.0
    # k=1: only the first slot counts, against an ideal of one grade-2 item
    assert ndcg_at_k(["D"], RELEVANT, 1) == pytest.approx(1 / 3)
    assert ndcg_at_k(RANKED, {}, 10) == 0.0


def test_recall() -> None:
    assert recall_at_k(RANKED, RELEVANT, 50) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, RELEVANT, 1) == 0.0
    assert recall_at_k(RANKED, {}, 50) == 0.0


def test_percentile_linear_interpolation() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)
    assert percentile([4, 1, 3, 2], 0) == 1
    assert percentile([4, 1, 3, 2], 100) == 4
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 50) == 0.0


def test_mean_and_score_query() -> None:
    assert mean([]) == 0.0
    assert mean([1.0, 0.0]) == 0.5
    scores = score_query(RANKED, RELEVANT)
    assert tuple(scores) == METRICS
    assert scores["hit@1"] == 0.0
    assert scores["mrr@10"] == 0.5
