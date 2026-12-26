from dataclasses import replace
from decimal import Decimal as D

import pytest
from capacity import (Plan, capacity_margin, cps_api, cps_self, first_win, flip_points,
                      monthly_cost, replicas, self_wins, utilization, win_intervals)

P = Plan()


def test_lesson_22_2_worked_example():
    n = 8_000_000
    assert replicas(n, P) == 7, "HINT: peak over mu*h, rounded up"
    assert monthly_cost(n, P) == D(21775)
    assert utilization(n, P) == pytest.approx(0.2205, abs=1e-4), "HINT: utilization uses mu, not mu*h"
    assert float(cps_self(n, P)) == pytest.approx(0.002725, abs=1e-6)
    assert not self_wins(n, P), "HINT: API wins at 8M in the lesson"


def test_exact_boundaries_and_floor():
    for k in range(3, 40):
        assert replicas(k * 1_209_600, P) == k, "HINT: an exact multiple must not round up"
        assert replicas(k * 1_209_600 + 1, P) == k + 1
        assert capacity_margin(k * 1_209_600, P) == pytest.approx(0, abs=1e-9)
    assert replicas(1, P) == 2, "HINT: redundancy floor"
    assert monthly_cost(1, replace(P, r_min=5)) == 9000 + 5 * 1825


def test_success_rates_matter_on_both_sides():
    assert cps_self(10**6, replace(P, success=0.5)) == pytest.approx(cps_self(10**6, P) * D("1.998"))
    assert cps_api(replace(P, api_success=0.5)) == D("0.004724"), "HINT: API spend over API successes"


def test_replica_boundaries_reverse_the_winner():
    runs = win_intervals(1, 15_000_000, P)
    assert len(runs) == 3, "HINT: the winner is not monotone in volume"
    (a, b), (c, d), (e, f) = runs
    assert a / 1e6 == pytest.approx(10.764, abs=0.002), "HINT: first win, Lesson 22.2"
    assert b == 9 * 1_209_600 and d == 10 * 1_209_600, "HINT: a new replica ends a winning run"
    assert c / 1e6 == pytest.approx(11.537, abs=0.002)
    assert e / 1e6 == pytest.approx(12.309, abs=0.002) and f == 15_000_000


def test_intervals_agree_with_point_checks():
    for plan in (P, replace(P, par=1.5), replace(P, success=0.95), replace(P, fixed_usd=D(0))):
        runs = win_intervals(1, 15_000_000, plan)
        for first, last in runs:
            assert self_wins(first, plan) and self_wins(last, plan), "HINT: ends are inside the run"
            assert first == 1 or not self_wins(first - 1, plan), "HINT: exact to one task"
            assert last == 15_000_000 or not self_wins(last + 1, plan)
        for n in range(1, 15_000_000, 99_991):
            assert any(x <= n <= y for x, y in runs) == self_wins(n, plan), "HINT: a winning run is missing"


def test_first_win_and_never():
    assert first_win(P) == win_intervals(1, 10**8, P)[0][0]
    assert first_win(replace(P, par=5)) is None, "HINT: replica cost per task can exceed the API price"


def test_lesson_22_6_flip_points():
    q = dict(success=0.915)
    target = D("0.002582")
    n = 8_000_000
    fixed = flip_points(lambda f: cps_self(n, replace(P, fixed_usd=D(str(round(f, 4))), **q)) < target,
                        0, 12000)
    assert fixed == [pytest.approx(6125, abs=2)], "HINT: solve self CPS = router CPS for F"
    par = flip_points(lambda x: cps_self(n, replace(P, par=round(x, 6), **q)) < target, 1, 4)
    assert par == [pytest.approx(2.268, abs=0.003)], \
        "HINT: the flip sits where a replica is added; use the month length Lesson 22.2 declares"


def test_flip_points_finds_every_change():
    got = flip_points(lambda x: int(x) % 2 == 0, 0.5, 4.5)
    assert got == pytest.approx([1, 2, 3, 4], abs=1e-4), "HINT: more than one crossing"
