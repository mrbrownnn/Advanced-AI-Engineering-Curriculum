"""Audit gap, stopping rule, and the over-optimization curve. Numbers come from Lesson 27.4."""
import math

import numpy as np
import pytest

from monitor import bon_kl, fit_rl_form, gap_interval, rl_peak, stop_and_rollback


def test_gap_interval_is_paired_over_prompts():
    base = np.random.default_rng(0).random(60)
    gap, low, high = gap_interval(base + 0.2, base)
    assert gap == pytest.approx(0.2) and high - low < 1e-9, \
        "HINT: every prompt has the same difference, so there is nothing left to vary."
    noisy = base + np.random.default_rng(1).normal(0.2, 0.3, 60)
    gap, low, high = gap_interval(noisy, base)
    se = (noisy - base).std() / 60 ** 0.5
    assert low < gap < high and 3.2 * se < high - low < 4.6 * se, "HINT: 2.5% and 97.5% quantiles over resampled prompts."


def test_stopping_rule_on_the_lesson_monitor():
    steps, gaps = [0, 200, 400], [(0.02, -0.02, 0.06), (0.05, 0.01, 0.09), (0.28, 0.21, 0.35)]
    assert stop_and_rollback(steps, gaps, 0.10) == (400, 200), "HINT: Lesson 27.4 example 4."
    assert stop_and_rollback(steps, gaps, 0.30) == (None, 400), "HINT: the rule did not fire, keep the last checkpoint."
    assert stop_and_rollback(steps, gaps, -0.05) == (0, None), "HINT: nothing earlier to return to."


def test_stopping_rule_waits_for_the_interval():
    steps, gaps = [0, 10, 20, 30], [(0.0, -0.1, 0.1), (0.15, 0.05, 0.25), (0.3, 0.2, 0.4), (0.0, -0.1, 0.1)]
    assert stop_and_rollback(steps, gaps, 0.10) == (20, 10), "HINT: use the low end. Stop at the first time it fires."


def test_peaks_and_best_of_n():
    d, value = rl_peak(1.0, 0.5)
    assert d == pytest.approx(math.e) and value == pytest.approx(1.359, abs=1e-3), "HINT: Lesson 27.4 example 1."
    d, value = rl_peak(0.7, 0.4)
    assert all(value >= x * (0.7 - 0.4 * math.log(x)) for x in (d * 0.9, d * 1.1)), "HINT: a peak beats its neighbours."
    assert [bon_kl(n) for n in (1, 16, 1000)] == pytest.approx([0, 1.835, 5.909], abs=1e-3), "HINT: natural log."


def test_fit_recovers_known_coefficients():
    d = np.array([0.0, 0.3, 0.8, 1.5, 2.5, 4.0])
    gain = np.array([9.0] + [x * (1.2 - 0.5 * math.log(x)) for x in d[1:]])
    got = fit_rl_form(d, gain)
    assert (got["alpha"], got["beta"]) == pytest.approx((1.2, 0.5)), "HINT: watch the sign of the log term. Drop d = 0."
    assert got["r2"] == pytest.approx(1) and got["rmse"] == pytest.approx(0, abs=1e-9), "HINT: an exact curve fits exactly."
    bad = fit_rl_form([0.5, 1, 1, 0.5], [0, 5, -5, 1])
    assert bad["r2"] < 0.2 and bad["rmse"] > 1, "HINT: r2 is 1 - RSS / TSS around the mean of the kept gains."
