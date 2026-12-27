import math

import pytest

from accounting import (discounted_return, effective_horizon, median_steps, proportion_interval,
                        robot_hours, steps_to_target, update_budget)


def test_return_and_horizon_match_lesson_wm11():
    assert math.isclose(discounted_return([0, 0, 1], 0.9), 0.81), "HINT: the reward at step k has weight gamma**k."
    assert math.isclose(discounted_return([2, 1], 0.5), 2.5), "HINT: the first reward is not discounted."
    assert discounted_return([], 0.9) == 0, "HINT: no rewards, no return."
    assert math.isclose(effective_horizon(0.9), 10) and math.isclose(effective_horizon(0.99), 100), \
        "HINT: sum the geometric series for a reward of 1 at every step."
    for bad in (1.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            effective_horizon(bad)


def test_budget_matches_lesson_wm14():
    assert tuple(update_budget(50_000, 10)) == (550_000, 500_000), "HINT: U = N_real (1 + n)."
    assert tuple(update_budget(100, 0)) == (100, 0), "HINT: with n = 0 nothing is imagined."
    assert math.isclose(robot_hours(1e6, 10), 27.78, abs_tol=0.01), "HINT: steps, then seconds, then hours."


def test_interval_matches_lesson_wm12():
    p, se, low, high = proportion_interval(14, 20)
    assert math.isclose(p, 0.7) and round(se, 4) == 0.1025, "HINT: the error shrinks with the square root of the visits."
    assert round(low, 2) == 0.50 and round(high, 2) == 0.90, "HINT: 1.96 standard errors on each side."
    assert proportion_interval(19, 20)[3] == 1.0, "HINT: a probability cannot exceed 1."
    with pytest.raises(ValueError):
        proportion_interval(0, 0)


def test_steps_to_target_counts_from_the_event_and_needs_a_run():
    curve = [(25, 0.9), (50, 0.1), (75, 0.6), (100, 0.7), (125, 0.8)]
    assert steps_to_target(curve, 0.6) == 25
    assert steps_to_target(curve, 0.6, hold=2) == 75, "HINT: a lucky single point is not a run; report where the run starts."
    assert steps_to_target(curve, 0.6, hold=4) is None, "HINT: an unfinished run is not an arrival."
    assert steps_to_target(curve, 0.6, since=50) == 25, "HINT: count from `since`, not from 0."
    assert steps_to_target(curve, 0.6, since=25) == 50, "HINT: the point at `since` was measured before the event."
    assert steps_to_target(curve, 0.95) is None


def test_median_keeps_censored_seeds():
    assert median_steps([300, 100, 200]) == 200
    assert median_steps([400, 100, 200, 300]) == 250
    assert median_steps([100, None, 200]) == 200, "HINT: a seed that never arrived is slower than every seed that did."
    assert median_steps([100, None, None]) is None, "HINT: more than half never arrived. There is no median to report."
    assert median_steps([100, 200, None, None]) is None, "HINT: one of the two middle values is unknown."
