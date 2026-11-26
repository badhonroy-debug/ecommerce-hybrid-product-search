"""Fusion methods with hand-computed expected values (SPEC §9)."""

from __future__ import annotations

import pytest

from shopsearch.interfaces import Candidate
from shopsearch.retrieval.fusion import (
    FusedCandidate,
    FusionMethod,
    convex,
    fuse,
    min_max,
    rrf,
    rrf_lists,
)


def C(pid: str, rank: int, score: float = 0.0) -> Candidate:  # noqa: N802 - short test helper
    return Candidate(pid, rank, score)


BM25 = [C("A", 1, 10.0), C("B", 2, 5.0), C("C", 3, 0.0)]
DENSE = [C("B", 1, 0.9), C("D", 2, 0.5)]


def _ids(rows: list[FusedCandidate]) -> list[str]:
    return [r.product_id for r in rows]


# ------------------------------------------------------------------ RRF
def test_rrf_hand_computed() -> None:
    fused = rrf(BM25, DENSE, k=60)
    # A = 1/61, B = 1/62 + 1/61, C = 1/63, D = 1/62
    expected = {"A": 1 / 61, "B": 1 / 62 + 1 / 61, "C": 1 / 63, "D": 1 / 62}
    assert _ids(fused) == ["B", "A", "D", "C"]
    for row in fused:
        assert row.score == pytest.approx(expected[row.product_id], abs=1e-15)
    b = fused[0]
    assert (b.rank, b.bm25_rank, b.dense_rank) == (1, 2, 1)
    assert b.bm25_contribution == pytest.approx(1 / 62)
    assert b.dense_contribution == pytest.approx(1 / 61)
    assert [r.rank for r in fused] == [1, 2, 3, 4]


def test_missing_list_contributes_zero() -> None:
    a = next(r for r in rrf(BM25, DENSE, k=60) if r.product_id == "A")
    assert a.dense_rank is None
    assert a.dense_score is None
    assert a.dense_contribution == 0.0
    assert a.score == a.bm25_contribution


def test_weighted_rrf_hand_computed() -> None:
    fused = rrf(BM25, DENSE, k=60, weight_bm25=2.0, weight_dense=0.5)
    # A = 2/61 = .032787, B = 2/62 + .5/61 = .040455, C = 2/63 = .031746, D = .5/62 = .008065
    assert _ids(fused) == ["B", "A", "C", "D"]
    assert fused[0].score == pytest.approx(2 / 62 + 0.5 / 61)
    assert fused[3].score == pytest.approx(0.5 / 62)


def test_rrf_k_changes_scores_not_membership() -> None:
    assert (
        set(_ids(rrf(BM25, DENSE, k=1)))
        == set(_ids(rrf(BM25, DENSE, k=100)))
        == {"A", "B", "C", "D"}
    )
    assert rrf(BM25, DENSE, k=1)[0].score == pytest.approx(1 / 3 + 1 / 2)
    with pytest.raises(ValueError, match="k must be"):
        rrf(BM25, DENSE, k=0)


# ------------------------------------------------------------------ tie-breaking
def test_ties_break_by_product_id_when_best_ranks_equal() -> None:
    fused = rrf([C("Z", 1)], [C("A", 1)], k=60)  # both 1/61, both best rank 1
    assert _ids(fused) == ["A", "Z"]
    assert fused[0].score == fused[1].score


def test_ties_break_by_better_individual_rank_first() -> None:
    # k=1: X = 1/(1+1) = 0.5 (bm25 #1 only); Y = 1/(1+3) + 1/(1+3) = 0.5 (bm25 #3, dense #3)
    fused = rrf([C("X", 1), C("Q", 2), C("A", 3)], [C("P", 1), C("R", 2), C("A", 3)], k=1)
    x, a = (next(r for r in fused if r.product_id == pid) for pid in ("X", "A"))
    assert x.score == a.score == 0.5
    assert _ids(fused).index("X") < _ids(fused).index("A")  # best rank 1 beats best rank 3


# ------------------------------------------------------------------ convex
def test_min_max_and_all_equal_guard() -> None:
    assert min_max([10.0, 5.0, 0.0]) == [1.0, 0.5, 0.0]
    assert min_max([3.0, 3.0]) == [1.0, 1.0]
    assert min_max([7.0]) == [1.0]
    assert min_max([]) == []
    assert min_max([-2.0, 2.0]) == [0.0, 1.0]  # negative BM25 scores are fine


def test_convex_hand_computed() -> None:
    fused = convex(BM25, DENSE, alpha=0.5)
    # bm25 norm: A 1, B .5, C 0 ; dense norm: B 1, D 0
    # A = .5*1 = .5 ; B = .5*.5 + .5*1 = .75 ; C = 0 ; D = 0
    scores = {r.product_id: r.score for r in fused}
    assert scores == pytest.approx({"A": 0.5, "B": 0.75, "C": 0.0, "D": 0.0})
    # C and D tie at 0: D's best rank (dense #2) beats C's (bm25 #3)
    assert _ids(fused) == ["B", "A", "D", "C"]
    b = fused[0]
    assert b.bm25_contribution == pytest.approx(0.25)
    assert b.dense_contribution == pytest.approx(0.5)


def test_convex_alpha_extremes_follow_one_list() -> None:
    # alpha 0 -> bm25 only: A 1, B .5, then C and D tie at 0; D's best rank (dense #2) < C's (3)
    only_bm25 = convex(BM25, DENSE, alpha=0.0)
    assert _ids(only_bm25) == ["A", "B", "D", "C"]
    assert [r.score for r in only_bm25] == pytest.approx([1.0, 0.5, 0.0, 0.0])
    # alpha 1 -> dense only: B 1, then A, D, C all 0, ordered by best rank (A #1, D #2, C #3)
    only_dense = convex(BM25, DENSE, alpha=1.0)
    assert _ids(only_dense) == ["B", "A", "D", "C"]
    assert [r.score for r in only_dense] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="alpha"):
        convex(BM25, DENSE, alpha=1.5)


def test_convex_shows_scale_sensitivity_that_rrf_avoids() -> None:
    """One huge BM25 outlier squashes every other BM25 score toward 0 under convex."""
    bm25 = [C("OUT", 1, 100.0), C("P", 2, 2.0), C("Q", 3, 1.0)]
    dense = [C("Q", 1, 0.80), C("P", 2, 0.79)]
    # convex, alpha .5: bm25 norm OUT 1, P (2-1)/99 = .0101, Q 0; dense norm Q 1, P 0
    #   OUT .5, Q .5, P .00505  -> P, ranked #2 by BOTH lists, comes last
    convex_rows = convex(bm25, dense, alpha=0.5)
    assert _ids(convex_rows)[-1] == "P"
    assert convex_rows[-1].score == pytest.approx(0.5 / 99)
    # RRF: OUT 1/61 = .01639, P 2/62 = .03226, Q 1/63 + 1/61 = .03227 -> agreement wins
    assert _ids(rrf(bm25, dense, k=60)) == ["Q", "P", "OUT"]


# ------------------------------------------------------------------ shared behaviour
@pytest.mark.parametrize("method", ["rrf", "weighted_rrf", "convex"])
def test_duplicates_appear_once_and_contributions_add_up(method: FusionMethod) -> None:
    bm25 = [C("A", 1, 3.0), C("B", 2, 2.0), C("A", 3, 1.0)]  # duplicate A: keep best (rank 1)
    dense = [C("B", 1, 0.9), C("A", 2, 0.8)]
    fused = fuse(method, bm25, dense, rrf_k=60, weight_bm25=1.5, weight_dense=0.5, alpha=0.3)
    assert sorted(_ids(fused)) == ["A", "B"]
    a = next(r for r in fused if r.product_id == "A")
    assert a.bm25_rank == 1
    for row in fused:
        assert row.score == pytest.approx(row.bm25_contribution + row.dense_contribution)


@pytest.mark.parametrize("method", ["rrf", "weighted_rrf", "convex"])
def test_empty_inputs(method: FusionMethod) -> None:
    assert fuse(method, [], [], rrf_k=60) == []
    only_dense = fuse(method, [], DENSE, rrf_k=60)
    assert _ids(only_dense) == ["B", "D"]
    assert all(r.bm25_rank is None for r in only_dense)


def test_fuse_dispatch_uses_weights_only_for_weighted_rrf() -> None:
    plain = fuse("rrf", BM25, DENSE, rrf_k=60, weight_bm25=9.0, weight_dense=0.1)
    assert plain[0].score == pytest.approx(1 / 62 + 1 / 61)  # weights ignored
    weighted = fuse("weighted_rrf", BM25, DENSE, rrf_k=60, weight_bm25=9.0, weight_dense=0.1)
    assert weighted[0].product_id == "A"
    assert weighted[0].score == pytest.approx(9 / 61)


# ------------------------------------------------------------------ N lists (query expansion)
def test_rrf_lists_with_one_list_per_kind_equals_rrf() -> None:
    bm25 = [Candidate("a", 1, 9.0), Candidate("b", 2, 5.0), Candidate("c", 3, 1.0)]
    dense = [Candidate("c", 1, 0.9), Candidate("d", 2, 0.8), Candidate("a", 3, 0.1)]
    assert rrf_lists([("bm25", bm25), ("dense", dense)], k=60) == rrf(bm25, dense, k=60)


def test_rrf_lists_sums_contributions_and_keeps_best_rank_per_kind() -> None:
    original = [Candidate("a", 1, 1.0)]
    paraphrase_bm25 = [Candidate("b", 1, 1.0), Candidate("a", 4, 0.5)]
    dense = [Candidate("b", 2, 0.9)]
    paraphrase_dense = [Candidate("b", 1, 0.95)]
    fused = rrf_lists(
        [("bm25", original), ("dense", dense), ("bm25", paraphrase_bm25),
         ("dense", paraphrase_dense)], k=10,
    )  # fmt: skip
    by_id = {f.product_id: f for f in fused}
    assert by_id["a"].bm25_rank == 1
    assert by_id["a"].dense_rank is None
    assert by_id["a"].bm25_contribution == pytest.approx(1 / 11 + 1 / 14)
    assert by_id["b"].bm25_rank == 1
    assert by_id["b"].dense_rank == 1
    assert by_id["b"].dense_contribution == pytest.approx(1 / 12 + 1 / 11)
    assert by_id["b"].score == pytest.approx(1 / 11 + 1 / 12 + 1 / 11)
    assert [f.product_id for f in fused] == ["b", "a"]  # found by more lists, ranked higher
    assert [f.rank for f in fused] == [1, 2]


def test_rrf_lists_rejects_bad_k() -> None:
    with pytest.raises(ValueError, match="k"):
        rrf_lists([("bm25", [])], k=0)
