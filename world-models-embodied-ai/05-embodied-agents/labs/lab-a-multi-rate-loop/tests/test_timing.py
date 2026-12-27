import math

import pytest

from timing import command_age, coverage_margin, largest_chunk, last_action_age


def test_worked_example_ages():
    first = command_age(0.05, 0.30, 0.0, 0.02)
    assert first == pytest.approx(0.37), "HINT: sensing, inference, queue and actuation all count."
    last = last_action_age(first, 25, 50)
    assert last == pytest.approx(0.85), "HINT: 25 actions have 24 periods between first and last."
    assert 0.2 * last == pytest.approx(0.17)
    assert last_action_age(first, 1, 50) == pytest.approx(first), "HINT: in a chunk of one, the last action is the first."


def test_coverage_margin_has_a_sign():
    assert coverage_margin(25, 50, 0.05, 0.30) == pytest.approx(0.15), "HINT: Lesson WM5.1 allows m up to 0.15 s."
    assert coverage_margin(10, 50, 0.05, 0.30) == pytest.approx(-0.15), "HINT: a shortfall must stay negative."


def test_guided_practice_has_no_solution():
    assert largest_chunk(0.05, 0.2, 0.37, 50) == 0, "HINT: the first action already misses a 0.25 s age budget."


@pytest.mark.parametrize("budget,first,hz", [(0.10, 0.37, 50), (0.10, 0.10, 50), (0.05, 0.07, 20), (0.08, 0.40, 50)])
def test_largest_chunk_is_the_boundary(budget, first, hz):
    h = largest_chunk(budget, 0.2, first, hz)
    assert h >= 1 and 0.2 * last_action_age(first, h, hz) <= budget + 1e-9, "HINT: this chunk misses the budget."
    assert 0.2 * last_action_age(first, h + 1, hz) > budget + 1e-9, "HINT: one more action would still fit."
