"""Lab D: acquisition, cost and adjudication (Lesson 8.6)."""
import numpy as np
import pytest

import acquisition as A
from world import votes


@pytest.mark.parametrize("items,mins,rate,gain,expect", [
    (400, 1.5, 30, 3.0, (10.0, 300, 0.75, 100)), (250, 4.0, 60, 3.2, (16.667, 1000, 1.28, 312.5)),
    (300, 2.5, 60, 3.4, (12.5, 750, 1.133, 220.59))])
def test_lesson_economics(items, mins, rate, gain, expect):
    e = A.round_economics(items, mins, rate, gain)
    got = (e["hours"], e["cost"], e["gain_per_100"], e["cost_per_point"])
    assert got == pytest.approx(expect, rel=1e-3), "HINT: minutes to hours, then times the rate."
    assert A.round_economics(items, mins, rate, 0)["cost_per_point"] is None, "HINT: no gain, no price per point."


def test_uncertainty():
    assert np.allclose(A.uncertainty([0, 0.25, 0.5, 0.9, 1]), [0, 0.5, 1, 0.2, 0]), "HINT: symmetric around 0.5."
    assert list(A.uncertain_order([0.9, 0.4, 0.5, 0.6, 0.5])) == [2, 4, 1, 3, 0], "HINT: ties keep the lower index first."


def test_diverse_order_avoids_a_clump():
    rng = np.random.default_rng(0)
    clump = rng.normal(0, 0.01, (50, 2))
    far = np.array([[5, 0], [0, 5], [-5, 0], [0, -5]], float)
    x = np.vstack([clump, far])
    p = np.r_[np.full(50, 0.5), np.full(4, 0.45)]
    p[7] = 0.5 + 1e-9
    assert set(A.uncertain_order(p)[:5]) <= set(range(50)), "HINT: uncertainty alone buys copies."
    got = list(A.diverse_order(p, x, 5, factor=11))
    assert len(set(got) & {50, 51, 52, 53}) == 4 and got[0] == 0, "HINT: start at the most uncertain, then maximize the nearest distance."
    assert set(A.diverse_order(p, x, 5, factor=2)) <= set(range(50)), "HINT: only the k * factor most uncertain are candidates."


def test_diverse_order_is_farthest_first():
    x = np.array([[0.0, 0], [1, 0], [4, 0], [10, 0], [9.5, 0]])
    p = [0.5, 0.49, 0.48, 0.47, 0.46]
    assert list(A.diverse_order(p, x, 4)) == [0, 3, 2, 1], "HINT: distance to the NEAREST chosen item, updated after every pick."
    all_ = A.diverse_order(p, x, 9)
    assert sorted(all_) == [0, 1, 2, 3, 4], "HINT: a small pool gives every item once."
    same = A.diverse_order([0.5] * 6, np.zeros((6, 2)), 4)
    assert len(set(same)) == 4, "HINT: identical points are still different items."


def test_fill_budget_does_not_cherry_pick():
    mins = np.array([1.0, 5.0, 1.0, 1.0])
    assert A.fill_budget([0, 2, 1, 3], mins, 4.0) == ([0, 2], 2.0), "HINT: stop at the first item that does not fit."
    assert A.fill_budget([0, 2, 3], mins, 3.0) == ([0, 2, 3], 3.0), "HINT: the budget itself may be used fully."


@pytest.mark.parametrize("v,out", [([1, 1, 1], (1, "agreed")), ([0, 0, None], (0, "agreed")), ([1, 0, 1], (1, "majority")),
                                   ([1, 0, None], (None, "escalate")), ([None, 1, None], (None, "escalate")),
                                   ([None] * 3, (None, "escalate"))])
def test_adjudicate(v, out):
    assert A.adjudicate(v) == out, "HINT: count cast votes only, and do not break ties by guessing."


def test_rater_disagreement_finds_the_weak_rater():
    rng = np.random.default_rng(0)
    n = 4000
    easy = np.column_stack([rng.choice([-2.0, 2.0], n), np.zeros(n)])
    y = (easy[:, 0] > 0).astype(int)
    d = A.rater_disagreement(votes(rng, easy, y, error=(0.02, 0.02, 0.20)))
    assert d[2] > 0.15 and max(d[:2]) < 0.05, f"{d}. HINT: judge each rater by the others only."
    d = A.rater_disagreement(votes(rng, np.zeros((n, 2)), rng.integers(0, 2, n), error=(0.02, 0.02, 0.02)))
    assert min(d) > 0.4, f"{d}. HINT: on ambiguous items everybody disagrees; that points at the guide, not at a rater."
    assert A.rater_disagreement([[None, 1, 0]]) == [None, None, None], "HINT: one other vote cannot be a jury."


def test_utility_at_cost():
    curve = [(300, 0.8), (100, 0.6), (200, 0.75)]
    assert [A.utility_at_cost(curve, c) for c in (100, 299, 300, 1e9)] == [0.6, 0.75, 0.8, 0.8], "HINT: last affordable point."
    assert A.utility_at_cost([(100, 0.7), (200, 0.6)], 250) == 0.6, "HINT: utility can fall; report what you have, not the best seen."
    with pytest.raises(ValueError):
        A.utility_at_cost(curve, 50)
