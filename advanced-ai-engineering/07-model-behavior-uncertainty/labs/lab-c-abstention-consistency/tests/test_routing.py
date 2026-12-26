import math

import numpy as np
import pytest

import routing as rt

Y = [1, 1, 1, 0, 1, 0, 1, 0, 1, 0]
QA = [0.95, 0.85, 0.75, 0.65, 0.65, 0.55, 0.45, 0.35, 0.25, 0.05]
QB = [0.6] * 5 + [0.4] * 5
COST = {"gain": 1, "harm": 4, "fallback_cost": 0.3}


@pytest.mark.parametrize("t,coverage,wrong,risk,rejected,right,utility", [
    (0.0, 1.0, 4, 0.40, 0, 0, -1.00),
    (0.5, 0.6, 2, 1 / 3, 4, 2, -0.52),
    (0.6, 0.5, 1, 0.20, 5, 2, -0.15),
    (0.7, 0.3, 0, 0.00, 7, 3, 0.09),
    (0.9, 0.1, 0, 0.00, 9, 5, -0.17),
])
def test_lesson_73_table(t, coverage, wrong, risk, rejected, right, utility):
    r = rt.operating_point(QA, Y, t, **COST)
    assert (r["accepted_wrong"], r["rejected"], r["rejected_right"]) == (wrong, rejected, right), "HINT: Recount this row of the Lesson 7.3 table by hand."
    assert (r["coverage"], r["risk"], r["utility"]) == pytest.approx((coverage, risk, utility)), "HINT: Risk divides by accepted items. Utility divides by all items."


def test_guided_practice_ties_and_empty_set():
    r = rt.operating_point(QB, Y, 0.6, **COST)
    assert r["coverage"] == 0.5 and r["utility"] == pytest.approx(-0.15), "HINT: The rule is score >= t, so a score equal to t is accepted."
    r = rt.operating_point(QB, Y, 0.61, **COST)
    assert r["coverage"] == 0 and r["risk"] is None, "HINT: The error rate of nothing is undefined, not 0."
    assert r["utility"] == pytest.approx(-0.30), "HINT: Rejecting everything still costs the fallback."


def test_fallback_can_fail():
    r = rt.operating_point(QA, Y, 0.6, **COST, fallback_success=0.8, fallback_fail_cost=2.0)
    assert r["utility"] == pytest.approx(-0.15 - 0.5 * 0.2 * 2.0), "HINT: Add the expected failure cost for rejected items only."


def test_sweep_covers_every_accepted_set():
    rows = rt.sweep(QA, Y, **COST)
    assert [r["t"] for r in rows] == sorted(set(QA)) + [math.inf], "HINT: One threshold per distinct score, plus one that accepts nothing."
    cov = [r["coverage"] for r in rows]
    assert cov[0] == 1 and cov[-1] == 0 and cov == sorted(cov, reverse=True), "HINT: Raising t can only shrink the accepted set."


def test_selection_respects_capacity():
    rows = [rt.operating_point(QA, Y, t, **COST) for t in (0.0, 0.5, 0.6, 0.7, 0.9)]
    assert rt.select_threshold(rows, 10, 1.0)["t"] == 0.7, "HINT: With no capacity limit, take the best utility."
    assert rt.select_threshold(rows, 10, 0.5)["t"] == 0.6, "HINT: 7 rejections do not fit a queue that takes 5 of 10."
    assert rt.select_threshold(rows[3:], 10, 0.5) is None, "HINT: If nothing fits, say so. Do not return an infeasible row."


def test_selection_tie_break():
    rows = [{"t": 0.9, "utility": 0.1, "coverage": 0.2, "rejected": 1}, {"t": 0.4, "utility": 0.1, "coverage": 0.6, "rejected": 1}]
    assert rt.select_threshold(rows, 10, 0.5)["t"] == 0.4, "HINT: Equal utility: serve more users directly."


def test_ranking_quality_shows_up_as_utility():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.7).astype(int)
    good, noise = y + rng.normal(0, 0.6, 4000), rng.normal(size=4000)
    best = [max(r["utility"] for r in rt.sweep(s, y, **COST)) for s in (good, noise)]
    assert best[0] > best[1] + 0.2, "HINT: A score that ranks well must reach a better operating point than noise."
