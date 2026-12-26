import math
from dataclasses import replace

import numpy as np
import pytest

from gate import Delta, Margins, delta_from_counts, gate_run, items_needed, paired_delta, release_decision

SAFE = Delta(400, 0, 0, 0.0, 0.0, 0.0, 0.0)
GAIN = Delta(400, 5, 85, 0.20, 0.0215, 0.158, 0.242)


@pytest.mark.parametrize("b, estimate, low, high", [(6, -1.0, -2.38, .38), (16, -3.5, -5.55, -1.45), (26, -6.0, -8.53, -3.47)])
def test_lesson_table(b, estimate, low, high):
    d = delta_from_counts(b, 2, 400)
    assert [100 * x for x in (d.estimate, d.low, d.high)] == pytest.approx([estimate, low, high], abs=0.006), \
        "HINT: the Lesson 19.6 table. SE = sqrt((b + c) - (b - c)^2 / n) / n."


def test_interval_matches_the_variance_of_item_differences():
    rng = np.random.default_rng(0)
    base, adapted = rng.random(300) < 0.8, rng.random(300) < 0.7
    d, diff = paired_delta(base, adapted), adapted.astype(float) - base
    assert d.estimate == pytest.approx(diff.mean()), "HINT: adapted minus base."
    assert d.se == pytest.approx(diff.std() / math.sqrt(300)), "HINT: derive the SE from d_i in {-1, 0, 1}."
    assert d.b == (diff < 0).sum() and d.c == (diff > 0).sum(), "HINT: b is what the adapted model lost."


def test_pairing_needs_equal_suites():
    with pytest.raises(ValueError):
        paired_delta([1, 1, 0], [1, 1])


def test_pairing_matters():
    same = paired_delta([1, 0] * 100, [1, 0] * 100)
    swapped = paired_delta([1, 0] * 100, [0, 1] * 100)
    assert same.estimate == swapped.estimate == 0 and same.se == 0 < swapped.se, \
        "HINT: equal pass rates can hide 200 changed items."


def test_gate_uses_the_lower_bound():
    seed1 = delta_from_counts(6, 2, 400)
    assert seed1.estimate > -0.02
    got = gate_run(GAIN, SAFE, seed1, SAFE, Margins())
    assert got == {"target": True, "general": True, "safety": False, "over_refusal": True, "pass": False}, \
        f"{got}. HINT: Lesson 19.6, seed 1: the point estimate is inside the margin and the run still fails."


def test_each_component_can_fail_alone():
    bad = delta_from_counts(30, 0, 400)
    weak = delta_from_counts(30, 50, 400)        # +5 points, lower bound about +0.7
    for i, name in enumerate(["target", "general", "safety", "over_refusal"]):
        parts = [GAIN, SAFE, SAFE, SAFE]
        parts[i] = weak if name == "target" else bad
        got = gate_run(*parts, Margins())
        assert [k for k, ok in got.items() if not ok] == [name, "pass"], f"{name}: {got}. HINT: four checks, all required."


def test_general_margin_is_its_own():
    edge = replace(SAFE, low=-0.018)
    got = gate_run(GAIN, edge, edge, edge, Margins())
    assert not got["general"] and got["safety"], "HINT: general and safety have different margins."
    assert gate_run(replace(GAIN, low=0.03), replace(SAFE, low=-0.015), SAFE, SAFE, Margins())["pass"], \
        "HINT: a bound on the threshold passes."


def test_release_decision():
    ok, bad = {"pass": True}, {"pass": False}
    assert release_decision([(0, ok), (1, ok), (2, ok)]) == "canary"
    assert release_decision([(0, ok), (1, bad), (2, ok)]) == "do not ship", "HINT: no majority vote was declared."
    assert release_decision([(0, ok), (0, ok), (0, ok)]) == "insufficient", \
        "HINT: three evaluations of one adapter measure evaluation noise, not training variance."
    assert release_decision([(0, bad)]) == "do not ship", "HINT: one failure is enough, whatever the number of runs."
    assert release_decision([]) == "insufficient"


@pytest.mark.parametrize("b, c, margin", [(0.015, 0.005, 0.02), (0.02, 0.02, 0.015), (0.01, 0.0, 0.03)])
def test_items_needed_is_the_smallest_size(b, c, margin):
    n = items_needed(b, c, margin)

    def low(size):
        return delta_from_counts(b * size, c * size, size).low

    assert low(n) >= -margin - 1e-12 > low(n - 1) - 1e-9, \
        f"n={n}: lower bound {low(n):.5f}, one item fewer {low(n - 1):.5f}. HINT: the smallest n whose bound clears the margin."


def test_items_needed_limits():
    assert items_needed(0.5, 0.25, 0.25) == items_needed(0.04, 0.01, 0.02) == math.inf, "HINT: no suite size rescues a true loss equal to the margin."
    assert items_needed(0, 0, 0.02) == 1
