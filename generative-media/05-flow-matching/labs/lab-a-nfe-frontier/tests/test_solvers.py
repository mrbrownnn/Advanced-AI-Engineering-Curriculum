"""Solvers and grids, checked on fields with known solutions."""
import math

import numpy as np
import pytest
import torch

from solvers import euler, heun, steps_for_nfe, time_grid
from toy import Counted, exact_field, rng, sample_noise

HSTEP = "HINT: the step is the gap between this grid value and the next."


def curved(x, t):
    return 2 * t


def cubic(x, t):
    return 3 * t * t


def test_worked_examples():
    for n in (1, 2, 4, 64):
        assert 1 - euler(curved, 0.0, time_grid(n))[-1] == pytest.approx(1 / n), "HINT: Euler uses the time at the START of a step."
    assert 1 - euler(cubic, 0.0, time_grid(2))[-1] == pytest.approx(0.625), HSTEP
    assert 1 - euler(cubic, 0.0, time_grid(4))[-1] == pytest.approx(0.34375), HSTEP
    assert euler(lambda x, t: 1.0, 0.0, time_grid(1))[-1] == pytest.approx(1)
    assert heun(curved, 0.0, time_grid(1))[-1] == pytest.approx(1), "HINT: average the velocities at both ends."


def test_state_dependent_field():
    def grow(x, t):
        return x
    assert euler(grow, 1.0, [0, 0.25, 1])[-1] == pytest.approx(1.25 * 1.75), HSTEP
    h1, h2 = 0.25, 0.75
    want = (1 + h1 + h1 ** 2 / 2) * (1 + h2 + h2 ** 2 / 2)
    assert heun(grow, 1.0, [0, h1, 1])[-1] == pytest.approx(want), \
        "HINT: the second velocity is taken at the predicted point, but the step starts from the old point."


def test_grid():
    assert time_grid(4) == pytest.approx([0, 0.25, 0.5, 0.75, 1])
    got = [1 - t for t in time_grid(4, shift=3)]
    assert got == pytest.approx([1, 0.9, 0.75, 0.5, 0]), \
        f"noise levels {got}. HINT: worked example of Lesson GM5.3. Which quantity does the shift act on?"
    for shift in (0.5, 1, 3):
        g = time_grid(7, shift)
        assert len(g) == 8 and g[0] == pytest.approx(0) and g[-1] == pytest.approx(1), "HINT: a shift never moves the ends."
        assert all(a < b for a, b in zip(g, g[1:])), "HINT: this module integrates forward, from noise to data."


def test_evaluations_and_path():
    grid = [0, 0.2, 1]
    x = torch.ones(3, 2)
    for solver, times in ((euler, [0, 0.2]), (heun, [0, 0.2, 0.2, 1])):
        field = Counted(lambda x, t: x + t)
        path = solver(field, x, grid)
        assert field.times == pytest.approx(times), "HINT: list the times at which this solver needs a velocity."
        assert len(path) == 3 and torch.equal(path[0], torch.ones(3, 2)) and torch.equal(x, torch.ones(3, 2)), \
            "HINT: return every state, and leave the input alone."


def test_order_of_convergence_on_the_real_field():
    z = sample_noise(400, rng(0)).double()
    truth = heun(exact_field, z, time_grid(400))[-1]
    for solver, low, high in ((euler, 0.8, 1.3), (heun, 1.6, 2.6)):
        ns = (24, 48, 96)
        errors = [float(((solver(exact_field, z, time_grid(n))[-1] - truth) ** 2).sum(1).mean().sqrt()) for n in ns]
        order = -np.polyfit([math.log(n) for n in ns], [math.log(e) for e in errors], 1)[0]
        assert low < order < high, f"{solver.__name__}: order {order:.2f}. HINT: Euler is first order, Heun is second."


def test_equal_budget():
    assert steps_for_nfe("euler", 4) == 4 and steps_for_nfe("heun", 4) == 2, "HINT: NFE, not steps."
    for solver, nfe in (("heun", 1), ("heun", 5), ("euler", 0), ("heun", 0)):
        with pytest.raises(ValueError):
            steps_for_nfe(solver, nfe)
            pytest.fail(f"{solver} accepted {nfe}. HINT: do not round a budget silently.")
