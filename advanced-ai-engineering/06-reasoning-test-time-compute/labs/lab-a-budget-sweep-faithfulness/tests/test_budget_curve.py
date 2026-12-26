"""Lab A: utility, stopping point, transitions, paired verdict (Lesson 6.5, Worked Example B)."""
import pytest

from budget_curve import best_budget, budget_curve, interval_verdict, paired_diff_ci, transitions

HU = "HINT: U = Q - lambda * C. Which rows belong in the denominator of Q?"
HP = "HINT: which unit did you resample, and did each item's two values stay together?"


def _rows(table, n=100):
    return [{"budget": b, "correct": i < round(q * n), "parsed": True, "cost": b}
            for b, q in table for i in range(n)]


def test_worked_example_b():
    curve = budget_curve(_rows([(4, .71), (1, .60), (8, .70), (2, .68)]), lam=0.02)
    assert [c["budget"] for c in curve] == [1, 2, 4, 8], "HINT: sort by budget before taking differences."
    assert [c["utility"] for c in curve] == pytest.approx([.58, .64, .63, .54]), HU
    assert curve[0]["marginal"] is None, "HINT: the first budget has nothing to compare with."
    assert [c["marginal"] for c in curve[1:]] == pytest.approx([.08, .015, -.0025]), \
        "HINT: divide the accuracy change by the cost change, not by one step."
    assert best_budget(curve) == 2 and best_budget(curve, "q") == 4, \
        "HINT: the most accurate budget and the most useful budget are different settings."


def test_unparsed_answers_stay_in_the_denominator():
    rows = [{"budget": 1, "correct": i < 4, "parsed": i < 5, "cost": 1.0} for i in range(10)]
    c = budget_curve(rows, lam=0.0)[0]
    assert c["n"] == 10 and c["q"] == pytest.approx(0.4), f"Dropping invalid parses hides truncation. {HU}"
    assert c["invalid_rate"] == pytest.approx(0.5), HU


def test_cost_is_executed_cost_not_the_cap():
    rows = [{"budget": 100, "correct": True, "parsed": True, "cost": c} for c in (10, 30)]
    rows += [{"budget": 200, "correct": True, "parsed": True, "cost": c} for c in (10, 30)]
    curve = budget_curve(rows, lam=0.01)
    assert curve[0]["cost"] == pytest.approx(20) and curve[0]["utility"] == pytest.approx(0.8), \
        "HINT: a cap that never binds costs nothing extra. Charge what was executed."
    assert curve[1]["marginal"] is None, "HINT: no extra cost was executed, so there is no marginal rate."
    assert best_budget(curve) == 100, "HINT: on a tie, prefer the smaller cap."


def test_transitions_show_what_the_mean_hides():
    before = {i: i < 50 for i in range(100)}
    after = {i: 10 <= i < 60 for i in range(100)}
    t = transitions(before, after)
    assert t == {"gained": 10, "lost": 10, "stayed_right": 40, "stayed_wrong": 40}, \
        "HINT: equal accuracy at two budgets can hide items that flipped both ways."
    with pytest.raises(ValueError):
        transitions({1: True}, {2: True})


def test_paired_ci_uses_the_pairing():
    before = {i: float(i % 2) for i in range(200)}
    after = {i: v + 0.1 for i, v in before.items()}
    mean, lo, hi = paired_diff_ci(before, after, seed=1)
    assert mean == pytest.approx(0.1), HP
    assert hi - lo < 1e-6, f"Every item changed by exactly 0.1, so the interval has no width. {HP}"
    with pytest.raises(ValueError):
        paired_diff_ci({1: 0.0}, {2: 0.0}, seed=1)


def test_ci_is_seeded_and_covers_noise():
    before = {i: 0.0 for i in range(100)}
    after = {i: 1.0 if i < 30 else (-1.0 if i < 50 else 0.0) for i in range(100)}
    a, b = paired_diff_ci(before, after, seed=3), paired_diff_ci(before, after, seed=3)
    assert a == b, "HINT: take the bootstrap stream from the seed."
    # normal approximation: 0.10 +- 1.96 * 0.70 / 10
    assert a[1] == pytest.approx(-0.037, abs=0.03) and a[2] == pytest.approx(0.237, abs=0.03), HP


def test_verdict_needs_the_whole_interval():
    H = "HINT: a point estimate below zero is not enough; compare the whole interval with the minimum effect."
    assert interval_verdict(-.10, -.05, .03) == "loses", H
    assert interval_verdict(-.10, -.01, .03) == "inconclusive", H
    assert interval_verdict(.04, .09, .03) == "gains", H
    assert interval_verdict(-.01, .09, .03) == "inconclusive", H
