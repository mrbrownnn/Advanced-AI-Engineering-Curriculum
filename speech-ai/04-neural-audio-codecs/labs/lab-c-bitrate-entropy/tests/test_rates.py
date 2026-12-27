"""Rates and level counts: worked numbers of Lesson 4.4, and what finite samples do to entropy."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from rates import adaptive_code_bits, levels_for_batch, plugin_entropy, rate_report, saturation_level, uniform_reference

streams = st.lists(st.integers(0, 7), min_size=1, max_size=80).map(np.array)


def test_plugin_entropy():
    assert plugin_entropy(np.array([0, 1, 2, 1, 1, 0])) == pytest.approx(1.459, abs=1e-3), "HINT: Lesson 4.2, in bits."
    assert plugin_entropy(np.array([5, 5, 5])) == 0, "HINT: one repeated index carries no information."
    assert plugin_entropy(np.arange(1024)) == pytest.approx(10), "HINT: uniform use reaches log2 K."


def test_reference_shows_what_a_small_sample_can_reach():
    rng = np.random.default_rng(0)
    small, large = uniform_reference(200, 1024, rng), uniform_reference(50_000, 1024, rng, repeats=3)
    assert small < math.log2(200), "HINT: 200 observations show at most 200 different indices."
    assert small == pytest.approx(7.46, abs=0.06), "HINT: draw from all `size` entries and average the plug-in entropy."
    assert 9.97 < large < 10, "HINT: with many observations the reference approaches log2 K."


def test_adaptive_coder_by_hand():
    # K = 2, prior 1/2: P = 1/2, then 1.5/2, then 0.5/3.
    want = -math.log2(1 / 2) - math.log2(1.5 / 2) - math.log2(0.5 / 3)
    assert adaptive_code_bits(np.array([0, 0, 1]), 2) == pytest.approx(want), \
        "HINT: the decoder cannot know the index before it is sent. Which counts may the coder use?"
    assert adaptive_code_bits(np.array([], dtype=int), 8) == 0, "HINT: nothing sent, nothing paid."


@settings(max_examples=80, deadline=None)
@given(streams)
def test_learning_the_statistics_costs_bits(idx):
    assert adaptive_code_bits(idx, 8) >= len(idx) * plugin_entropy(idx) - 1e-9, \
        "HINT: plug-in entropy assumes that the decoder already knows the frequencies."


@settings(max_examples=40, deadline=None)
@given(streams, st.randoms())
def test_adaptive_cost_depends_on_counts_only(idx, random):
    other = idx.tolist()
    random.shuffle(other)
    assert adaptive_code_bits(np.array(other), 8) == pytest.approx(adaptive_code_bits(idx, 8)), \
        "HINT: with these counts, the order of the indices does not change the total."


def test_adaptive_cost_approaches_entropy():
    idx = np.random.default_rng(1).choice(8, 20_000, p=[.4, .3, .2, .1, 0, 0, 0, 0])
    assert adaptive_code_bits(idx, 8) / len(idx) == pytest.approx(1.846, abs=0.02), "HINT: Guided Practice 4.2 (a)."


def test_rate_report():
    rng = np.random.default_rng(2)
    codes = np.stack([np.zeros(4000, int), rng.integers(0, 2, 4000)], 1)
    r = rate_report(codes, 1024, 75.0)
    assert (r["nominal_bps"], r["tokens_per_s"]) == (1500, 150), "HINT: neither depends on the code statistics."
    assert r["entropy_bps"] == pytest.approx(75, abs=0.2), "HINT: level 1 is constant, level 2 is a fair coin."
    assert r["entropy_bps"] < r["adaptive_bps"] < 200, "HINT: per level, bits per frame times frames per second."
    double = rate_report(np.concatenate([codes, codes]), 1024, 75.0)
    assert double["adaptive_bps"] < r["adaptive_bps"], "HINT: a rate is per second. The learning cost spreads out."
    same = rate_report(np.stack([codes[:, 1]] * 2, 1), 1024, 75.0)
    assert same["entropy_bps"] == pytest.approx(150, abs=0.4), "HINT: each level keeps its own table."


@pytest.mark.parametrize("curve,tol,want", [
    ([5, 3, 2, 1.6, 1.5], 0.5, 3), ([5, 3, 2, 1.6, 1.5], 0.49, 4), ([5, 3, 2, 1.6, 1.5], 9, 1),
    ([5, 1.5, 3, 1.5, 1.5], 0.5, 4), ([5, 4, 3], 0, 3), ([1.0, 1.1, 2.0], 0.5, 3)])
def test_saturation(curve, tol, want):
    assert saturation_level(np.array(curve, float), tol) == want, f"{curve}, tolerance {tol}. HINT: from q upward, all of them."


def test_dropout_rule():
    rng = np.random.default_rng(3)
    draws = np.stack([levels_for_batch(12, 9, 0.5, rng) for _ in range(6000)])
    assert (draws[:, 6:] == 9).all(), "HINT: int(12 * 0.5) = 6 examples are dropped, the rest keep all levels."
    assert set(np.unique(draws[:, :6])) == set(range(1, 10)), "HINT: uniform over 1..Q, both ends included."
    assert (draws == 9).mean() == pytest.approx(0.556, abs=0.01), "HINT: P(all) = (1 - p) + p / Q."
    assert draws.mean() == pytest.approx(7.0, abs=0.05), "HINT: Lesson 4.4 worked example."


def test_dropout_floors_per_batch():
    rng = np.random.default_rng(4)
    assert all(levels_for_batch(1, 9, 0.5, rng).tolist() == [9] for _ in range(50)), "HINT: int(0.5) is 0."
    full = np.stack([levels_for_batch(3, 9, 0.5, rng) for _ in range(500)]) == 9
    assert full[:, 1:].all() and not full[:, 0].all(), "HINT: the realised fraction is not p for small batches."
