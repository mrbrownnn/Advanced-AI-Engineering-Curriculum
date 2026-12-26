"""Lab B: the four models of Lesson 6.2, checked by worked numbers and by enumeration."""
from itertools import combinations, product

import pytest

from passk import finite_pass_at_k, iid_pass_at_k, majority_correct, population_pass_at_k, same_item_correlation

HI = "HINT: start from the complement: what must happen for no candidate to be correct?"
HP = "HINT: compute pass@k per item, then average. Averaging p first answers a different question."
HF = "HINT: count the size-k subsets of the n observed candidates that contain no correct one."


def test_iid_baseline():
    assert iid_pass_at_k(.4, 3) == pytest.approx(.784), HI
    assert iid_pass_at_k(.4, 1) == pytest.approx(.4) and iid_pass_at_k(0, 9) == 0 and iid_pass_at_k(1, 2) == 1, HI
    for bad in ((1.2, 3), (-.1, 3), (.4, 0)):
        with pytest.raises(ValueError):
            iid_pass_at_k(*bad)


def test_majority_matches_enumeration():
    assert majority_correct(.4, 3) == pytest.approx(.352), "HINT: add the probabilities of 2 and of 3 correct votes."
    assert majority_correct(.4, 5) == pytest.approx(.31744), "HINT: for k=5 a majority needs 3, 4 or 5."
    p, k = .63, 7
    brute = sum(p ** sum(v) * (1 - p) ** (k - sum(v)) for v in product((0, 1), repeat=k) if sum(v) > k / 2)
    assert majority_correct(p, k) == pytest.approx(brute), "HINT: how many orderings give j correct votes?"
    with pytest.raises(ValueError):
        majority_correct(.4, 4)


def test_unequal_difficulty():
    assert population_pass_at_k([.8, 0], 3) == pytest.approx(.496), HP
    assert population_pass_at_k([.3, .3], 4) == pytest.approx(iid_pass_at_k(.3, 4)), HP
    ps = [.05, .2, .5, .95]
    assert population_pass_at_k(ps, 5) < iid_pass_at_k(sum(ps) / 4, 5), HP
    assert population_pass_at_k(ps, 1) == pytest.approx(sum(ps) / 4), HP


def test_same_item_correlation():
    H = "HINT: draws are independent given the item, so E[X1 X2] is the mean of p_i squared."
    assert same_item_correlation([.8, 0]) == pytest.approx(2 / 3), H
    assert same_item_correlation([.4, .4]) == pytest.approx(0), H
    assert same_item_correlation([1, 0]) == pytest.approx(1), H
    assert same_item_correlation([1, 1]) == 0, "HINT: no variance, so report 0 instead of dividing by 0."


def test_finite_estimator_matches_subset_enumeration():
    assert finite_pass_at_k(5, 2, 3) == pytest.approx(.9), HF
    for n in range(1, 7):
        for c in range(n + 1):
            for k in range(1, n + 1):
                sets = list(combinations([1] * c + [0] * (n - c), k))
                want = sum(any(s) for s in sets) / len(sets)
                assert finite_pass_at_k(n, c, k) == pytest.approx(want), f"n={n} c={c} k={k}. {HF}"
    for bad in ((3, 1, 4), (3, 4, 2), (3, 1, 0)):
        with pytest.raises(ValueError):
            finite_pass_at_k(*bad)
