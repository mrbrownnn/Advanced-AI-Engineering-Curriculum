import numpy as np
import pytest

import control
from cem import CEMConfig
from control import (decision_ms, model_steps, periods_late, run_mpc, run_open_loop, shift_plan)
from plants import cart_step, cart_task

CFG = CEMConfig(horizon=5)
S0 = np.zeros(1)


def error(log, tail=1):
    return 1 - np.mean([row["next_state"][0] for row in log[-tail:]])


def test_budget_worked_example():
    cfg = CEMConfig(horizon=15, samples=500, iterations=3)
    assert model_steps(cfg) == 22_500, "HINT: Lesson WM3.1, S = N * H * I."
    assert abs(decision_ms(cfg, 0.8) - 36.0) < 1e-9, "HINT: one batched step already covers all N samples."


def test_periods_late():
    got = [periods_late(ms, 50) for ms in (0, 36, 50, 51, 100, 101, 260)]
    assert got == [0, 0, 0, 1, 1, 2, 5], f"{got}. HINT: a plan ready exactly at the deadline is on time."


def test_shift_plan():
    plan = np.array([1.0, 2.0, 3.0])
    assert np.allclose(shift_plan(plan), [2, 3, 0]), "HINT: the first action has been executed. The new last one is unknown."
    assert np.allclose(plan, [1, 2, 3]), "HINT: do not change the plan you were given; it may still be executed."


def test_open_loop_keeps_bias_and_push():
    log = run_open_loop(cart_step, cart_task(0.02), S0, 20, CFG)
    assert len(log) == 20 and all(row["action"] == 0 for row in log[5:]), "HINT: after H actions the plan is used up."
    # equal actions with the effort term: H a = (1 - H b) * H / (H + 1/5)
    assert abs(error(log) - (1 - 0.9 * 5 / 5.2)) < 0.02, f"error {error(log)}. HINT: the plan believes the biased model."
    clean = run_open_loop(cart_step, cart_task(0.0), S0, 20, CFG)
    pushed = run_open_loop(cart_step, cart_task(0.0), S0, 20, CFG, pushes={2: np.array([-0.1])})
    assert abs(error(pushed) - error(clean) - 0.1) < 1e-9, "HINT: open loop must carry the whole push to the end."


@pytest.mark.parametrize("horizon", [5, 10])
def test_mpc_offset_and_its_removal(horizon):
    cfg = CEMConfig(horizon=horizon)
    biased = run_mpc(cart_step, cart_task(0.02), S0, 70, cfg)
    free = run_mpc(cart_step, cart_task(0.02), S0, 70, cfg, offset_free=True)
    assert abs(error(biased, 20) - horizon * 0.02) < 0.03, \
        f"offset {error(biased, 20):.3f}, Lesson WM3.1 derives H*b = {horizon * 0.02}. HINT: does each plan start at the real state?"
    assert abs(error(free, 20)) < 0.03, f"offset {error(free, 20):.3f}. HINT: is the residual observed minus predicted?"
    assert np.allclose(free[-1]["offset"], -0.02), "HINT: take the residual against task.model alone, not the corrected model."
    assert np.allclose(biased[-1]["offset"], 0), "HINT: offset_free=False must not correct the model."


def test_mpc_forgets_a_push():
    log = run_mpc(cart_step, cart_task(0.0), S0, 50, CFG, pushes={5: np.array([-0.1])})
    assert np.allclose(log[5]["next_state"], log[5]["state"] + log[5]["action"] - 0.1), "HINT: the push acts on the real state."
    assert abs(error(log)) < 0.02, "HINT: plan from the state the cart is really in."


def test_every_plan_starts_from_the_environment():
    log = run_mpc(cart_step, cart_task(0.02), S0, 10, CFG, pushes={3: np.array([0.5])})
    for before, after in zip(log, log[1:]):
        assert np.allclose(after["plan_state"], before["next_state"]), \
            "HINT: a plan that starts from the PREDICTED state is open loop in disguise."


@pytest.fixture
def labelled_planner(monkeypatch):
    """A fake planner: action i of the plan made at step t is t + i / 10. Records its inputs."""
    calls = []

    def fake(task, s0, mean, cfg, rng, offset=0.0):
        calls.append({"mean": np.array(mean), "offset": np.array(offset)})
        return len(calls) - 1 + np.arange(cfg.horizon) / 10

    monkeypatch.setattr(control, "plan_cem", fake)
    return calls


def actions(**kw):
    return [row["action"] for row in run_mpc(lambda s, a: s, cart_task(), S0, 5, CFG, **kw)]


def test_late_plans(labelled_planner):
    assert np.allclose(actions(), [0, 1, 2, 3, 4]), "HINT: on time means the newest plan's first action."


def test_late_plans_execute_old_first_actions(labelled_planner):
    assert np.allclose(actions(late=2), [0, 0, 0, 1, 2]), \
        "HINT: at step t only the plan made at step t - late is ready. Before that, do nothing."


def test_use_age_reads_the_action_meant_for_now(labelled_planner):
    assert np.allclose(actions(late=2, use_age=True), [0, 0, 0.2, 1.2, 2.2]), \
        "HINT: a plan that is 2 steps old already contains an action for the current step."


def test_warm_start_uses_the_shifted_plan(labelled_planner):
    actions()
    assert np.allclose(labelled_planner[0]["mean"], 0), "HINT: there is nothing to shift at the first step."
    assert np.allclose(labelled_planner[3]["mean"], [2.1, 2.2, 2.3, 2.4, 0]), "HINT: shift the plan of the step before."
    labelled_planner.clear()
    actions(warm_start=False)
    assert all(np.allclose(c["mean"], 0) for c in labelled_planner), "HINT: a cold start begins from zeros every time."


def test_latency_uses_the_clock():
    ticks = iter(np.arange(100) * 0.007)
    log = run_mpc(cart_step, cart_task(), S0, 4, CFG, clock=lambda: float(next(ticks)))
    assert np.allclose([row["plan_ms"] for row in log], 7.0), \
        "HINT: two clock readings per step, right around the planner; seconds to milliseconds."
