import math

import pytest
from arms import Outcome
from metrics import (cost_per_success, critical_path, debate_input_tokens, independent_diff,
                     paired_diff, summarize)
from world import Call


def test_lesson_37_1_intervals():
    d, lo, hi = independent_diff(110, 200, 88, 200)
    assert (round(d, 2), round(lo, 3), round(hi, 3)) == (0.11, 0.013, 0.207), "HINT: Lesson 37.1 step 1"
    d, lo, hi = independent_diff(110, 200, 104, 200)
    assert (round(d, 2), round(lo, 3), round(hi, 3)) == (0.03, -0.068, 0.128), "HINT: Lesson 37.1 step 2"


def test_lesson_37_5_cost_per_success():
    ok = [True] * 44 + [False] * 56
    usd = cost_per_success([11_500] * 100, ok, 0.0525 / 11_500)
    assert usd == pytest.approx(0.0525 / 0.44), "HINT: failed tasks are paid for too"
    assert cost_per_success([10], [False], 1.0) == math.inf


def test_paired_uses_the_pairing():
    a = [True, False] * 100
    mean, lo, hi = paired_diff(a, a)
    assert (mean, lo, hi) == (0, 0, 0), "HINT: identical arms on the same tasks never differ"
    b = [False] + a[1:]
    mean, lo, hi = paired_diff(a, b)
    assert mean == pytest.approx(0.005) and hi - lo == pytest.approx(2 * 1.96 * 0.005, rel=1e-6)
    with pytest.raises(ValueError):
        paired_diff(a, a[:-1])


def test_lesson_37_2_critical_path():
    assert critical_path(20, [40, 55, 30], 15, True) == 90
    assert critical_path(20, [40, 55, 30], 15, False) == 160


def test_lesson_37_5_debate_tokens():
    assert debate_input_tokens(3, 2, 300, 200) == 6_300, "HINT: Lesson 37.5 step 2"
    assert debate_input_tokens(5, 2, 300, 200) == 14_500


def test_summary_separates_requested_from_measured():
    calls = (Call("solo", 1000, 9000, 1500, 500),)
    s = summarize([Outcome(0, True, calls, 2.0), Outcome(1, False, calls, 4.0)])
    assert s["offered"] == 2 and s["success"] == 0.5 and s["calls_per_task"] == 1
    assert s["tokens_per_task"] == 3000 and s["requested_tokens_per_task"] == 10_500, \
        "HINT: two different numbers; a silent cap separates them"
    assert s["success_per_1k_tokens"] == pytest.approx(0.5 / 3)
    assert s["cost_per_success"] == pytest.approx(6000 * 5e-6) and s["wall_s"] == 3.0
    with pytest.raises(ValueError):
        summarize([])
