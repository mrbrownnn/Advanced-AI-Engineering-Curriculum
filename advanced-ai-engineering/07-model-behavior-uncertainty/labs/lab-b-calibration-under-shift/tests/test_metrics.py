import math
import time
import warnings

import numpy as np
import pytest

import metrics as mt

Y = [1, 1, 1, 0, 1, 0, 1, 0, 1, 0]
QA = [0.95, 0.85, 0.75, 0.65, 0.65, 0.55, 0.45, 0.35, 0.25, 0.05]
QB = [0.6] * 5 + [0.4] * 5
TWO = (0.0, 0.5, 1.0)
SEE = "HINT: Redo the Lesson 7.2 worked example by hand and compare the first step that differs."


def test_worked_example_proper_scores():
    assert mt.brier(QA, Y) == pytest.approx(0.1925), SEE
    assert mt.brier(QB, Y) == pytest.approx(0.22), SEE
    assert mt.nll(QA, Y)[0] == pytest.approx(0.5447, abs=1e-3), SEE + " NLL uses the natural log."
    assert mt.nll(QB, Y)[0] == pytest.approx(0.6325, abs=1e-3), SEE


def test_worked_example_ece_depends_on_bins():
    got = [mt.ece(QA, Y), mt.ece(QB, Y), mt.ece(QA, Y, TWO), mt.ece(QB, Y, TWO)]
    assert got == pytest.approx([0.07, 0.10, 0.13, 0.10]), SEE + " List the members of each bin."


def test_worked_example_auroc():
    assert mt.auroc(QA, Y) == pytest.approx(18.5 / 24), SEE + " Ties count one half."
    assert mt.auroc(QB, Y) == pytest.approx(17 / 24), SEE


def test_guided_practice():
    y, q = [1, 0, 1, 1], [0.9, 0.3, 0.6, 0.8]
    assert mt.brier(q, y) == pytest.approx(0.075), SEE
    assert mt.nll(q, y)[0] == pytest.approx(0.2990, abs=1e-4), SEE
    assert mt.ece(q, y, TWO) == pytest.approx(0.25), SEE


def test_bin_edges():
    t = mt.reliability_table([0.0, 0.5, 1.0], [0, 1, 1], TWO)
    assert [(r["lo"], r["hi"], r["n"]) for r in t] == [(0.0, 0.5, 1), (0.5, 1.0, 2)], \
        "HINT: An item exactly on an inner edge goes up. The last bin includes 1.0."
    t = mt.reliability_table([0.21, 0.25], [0, 1])
    assert len(t) == 1 and t[0]["mean_q"] == pytest.approx(0.23), "HINT: Skip empty bins, and use the mean forecast, not the bin center."


def test_nll_is_honest_about_certainty():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value, bad = mt.nll([1.0, 1.0, 0.0, 0.5], [1, 0, 1, 1])
        assert value == math.inf and bad == [1, 2], "HINT: Certain and wrong costs infinity. Report which items did it."
        assert mt.nll([1.0, 0.0], [1, 0]) == (0.0, []), "HINT: Certain and right costs nothing."
        value, bad = mt.nll([1.0, 1.0, 0.5], [1, 0, 1], eps=0.01)
    assert bad == [0, 1], "HINT: With eps, count every item that clipping changed, right or wrong."
    want = -(math.log(0.99) + math.log(0.01) + math.log(0.5)) / 3
    assert value == pytest.approx(want), "HINT: Clip to [eps, 1 - eps] before taking logs."


def test_proper_scores_reward_honesty():
    rng = np.random.default_rng(0)
    y = (rng.random(50_000) < 0.7).astype(int)
    for score in (mt.brier, lambda q, y: mt.nll(q, y)[0]):
        loss = {q: score(np.full(len(y), q), y) for q in (0.5, 0.7, 0.9)}
        assert min(loss, key=loss.get) == 0.7, "HINT: If the event happens 70% of the time, saying 0.7 must win."


def test_auroc_properties():
    rng = np.random.default_rng(1)
    q = rng.random(20_000).round(2)
    y = (rng.random(20_000) < q).astype(int)
    start = time.process_time()
    a = mt.auroc(q, y)
    assert time.process_time() - start < 1, "HINT: Use ranks instead of all pairs."
    assert mt.auroc(q ** 3, y) == pytest.approx(a), "HINT: Only the order of the scores may matter."
    assert mt.auroc(1 - q, y) == pytest.approx(1 - a), "HINT: Reversing the order must mirror the AUROC."
    assert mt.auroc(np.zeros(5), [0, 1, 0, 1, 1]) == pytest.approx(0.5), "HINT: All tied means no ranking information."
    assert mt.auroc([0.1, 0.2], [1, 1]) is None, "HINT: Ranking needs both classes."


def test_bootstrap_resamples_units():
    """60 users, 25 identical items each. Only 60 independent draws exist."""
    rng = np.random.default_rng(2)
    per_user = (rng.random(60) < 0.5).astype(float)
    units, y = np.repeat(np.arange(60), 25), np.repeat(per_user, 25)
    lo, hi = mt.unit_bootstrap_ci(units, lambda i: y[i].mean(), n_boot=400, seed=3)
    want = 2 * 1.96 * per_user.std() / math.sqrt(60)
    assert 0.8 * want < hi - lo < 1.2 * want, \
        f"width {hi - lo:.3f}. HINT: Repeating one user's answer 25 times adds no information, so it must not narrow the interval."
    assert (lo, hi) == mt.unit_bootstrap_ci(units, lambda i: y[i].mean(), n_boot=400, seed=3), "HINT: Take the randomness from the seed."


def test_bootstrap_keeps_whole_units():
    units = np.array([7, 7, 7, 9, 4, 4])
    sizes = {7: 3, 9: 1, 4: 2}
    seen = []

    def stat(i):
        ids, counts = np.unique(units[i], return_counts=True)
        assert all(c % sizes[u] == 0 for u, c in zip(ids, counts)), "HINT: A drawn unit brings all of its items."
        seen.append(sum(c // sizes[u] for u, c in zip(ids, counts)))
        return 0.0
    mt.unit_bootstrap_ci(units, stat, n_boot=50, seed=0)
    assert set(seen) == {3}, "HINT: Draw as many units as there are distinct units, with replacement."
