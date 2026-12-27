import dataclasses

import numpy as np
from hypothesis import given, settings, strategies as st

from cem import CEMConfig, cem_update, mppi_weights, plan_cem, rollout_costs
from plants import Task, cart_task, pendulum_task


def test_cem_update_worked_example():
    a = np.array([0.2, 0.9, -0.4, 0.6, 1.3, 0.1])
    mean, std = cem_update(a[:, None], (a - 0.7) ** 2, 3)
    assert np.shape(mean) == (1,) and np.shape(std) == (1,), "HINT: one mean and one std per time step."
    assert abs(mean[0] - 0.5667) < 1e-4, f"mean {mean[0]}. HINT: the elites are 0.6, 0.9 and 0.2."
    assert abs(std[0] - 0.2867) < 1e-4, f"std {std[0]}. HINT: Lesson WM3.2 uses the population std."


def test_cem_update_fits_each_time_step():
    plans = np.array([[0.0, 5.0], [2.0, 7.0], [100.0, 100.0]])
    mean, std = cem_update(plans, [1.0, 2.0, 3.0], 2)
    assert np.allclose(mean, [1, 6]) and np.allclose(std, [1, 1]), \
        "HINT: rank whole plans, then average the elites step by step."


def test_mppi_worked_example_and_temperature():
    w = mppi_weights([1, 2, 4], 1.0)
    assert np.allclose(w, [0.7054, 0.2595, 0.0351], atol=1e-4), f"{w}. HINT: Lesson WM3.2, lambda = 1."
    assert np.allclose(mppi_weights([1, 2, 4], 0.25), [0.982, 0.018, 0.0], atol=1e-3), \
        "HINT: a small lambda is greedy. Do you divide by lambda or multiply?"


@settings(deadline=None, max_examples=50)
@given(st.lists(st.floats(-100, 100), min_size=1, max_size=20), st.floats(0.01, 10), st.floats(-1e6, 1e6))
def test_mppi_weights_ignore_a_constant(costs, lam, shift):
    w = mppi_weights(np.array(costs), lam)
    assert np.isfinite(w).all() and abs(w.sum() - 1) < 1e-9, "HINT: large costs underflow to zero before you divide."
    assert np.allclose(w, mppi_weights(np.array(costs) + shift, lam), atol=1e-4), \
        "HINT: only cost differences matter."


def toy_task():
    return Task(model=lambda s, a: s + a[..., None], stage_cost=lambda s, a: s[..., 0] + 10 * a,
                terminal_cost=lambda s: 100 * s[..., 0], a_max=1.0)


def test_rollout_costs_by_hand():
    # s0 = 1, a = (1, 2): states 1, 2, 4. Stage costs 1 + 10 and 2 + 20, terminal 400.
    got = rollout_costs(toy_task(), np.array([1.0]), np.array([[1.0, 2.0], [0.0, 0.0]]))
    assert np.allclose(got, [433, 102]), \
        f"{got}, want [433, 102]. HINT: charge each action at the state where it is taken; s_H gets only the terminal cost."


def test_rollout_costs_adds_offset_every_step():
    got = rollout_costs(toy_task(), np.array([0.0]), np.zeros((1, 3)), offset=np.array([1.0]))
    assert np.allclose(got, [0 + 1 + 2 + 300]), f"{got}. HINT: the offset enters the state, so it accumulates."


def test_plan_reaches_a_known_optimum():
    # arrive: equal actions a = e / (H + 1/5) minimise the sum of a^2 plus 5 (H a - e)^2.
    cfg = CEMConfig(horizon=5)
    for bias, offset in ((0.0, 0.0), (0.02, 0.0), (0.02, -0.02)):
        plan = plan_cem(cart_task(bias), np.zeros(1), np.zeros(5), cfg, np.random.default_rng(0), offset)
        want = (1 - 5 * (bias + offset)) / 5.2
        assert np.abs(plan - want).max() < 0.06, \
            f"plan {plan}, want about {want:.3f} everywhere. HINT: does every iteration resample around the new mean?"


def test_plan_scores_clipped_actions():
    seen = []
    base = toy_task()
    task = dataclasses.replace(base, stage_cost=lambda s, a: (seen.append(np.abs(a).max()), base.stage_cost(s, a))[1],
                               a_max=0.2)
    plan = plan_cem(task, np.zeros(1), np.zeros(4), CEMConfig(horizon=4, std0=2.0), np.random.default_rng(0))
    assert max(seen) <= 0.2 + 1e-9 and np.abs(plan).max() <= 0.2 + 1e-9, "HINT: clip before you score."


def test_plan_budget_and_std_floor():
    calls = []
    base = pendulum_task()
    task = dataclasses.replace(base, model=lambda s, a: (calls.append(len(a)), base.model(s, a))[1])
    cfg = CEMConfig(horizon=6, samples=50, elites=1, iterations=4, std0=0.5, std_min=0.1)
    spreads = []
    task = dataclasses.replace(task, stage_cost=lambda s, a: (spreads.append(np.std(a)), base.stage_cost(s, a))[1])
    plan_cem(task, np.array([0.1, 0.0]), np.zeros(6), cfg, np.random.default_rng(0))
    assert sum(calls) == 50 * 6 * 4, f"{sum(calls)} model steps, want N*H*I = 1200. HINT: score each plan once."
    assert min(spreads) > 0.02, "HINT: with one elite the fitted std is 0. The floor must apply between iterations."
