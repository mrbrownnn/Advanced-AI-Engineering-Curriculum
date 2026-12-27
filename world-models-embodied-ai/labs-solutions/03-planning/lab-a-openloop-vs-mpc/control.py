"""Execution modes and compute budgets (Lesson WM3.1)."""
from __future__ import annotations

import math
import time

import numpy as np

from cem import CEMConfig, plan_cem
from plants import Task


def model_steps(cfg: CEMConfig) -> int:
    """Model steps per decision, S = N * H * I."""
    return cfg.samples * cfg.horizon * cfg.iterations


def decision_ms(cfg: CEMConfig, batched_step_ms: float) -> float:
    """Planning time when ONE model step for a batch of all N samples takes batched_step_ms."""
    return cfg.horizon * cfg.iterations * batched_step_ms


def periods_late(plan_ms: float, period_ms: float) -> int:
    """Whole control periods between reading the state and having the plan.

    0 when the plan is ready within its own period (plan_ms <= period_ms), 1 when it is
    ready within the next one, and so on.
    """
    return max(0, math.ceil(plan_ms / period_ms) - 1)


def shift_plan(plan) -> np.ndarray:
    """Warm start for the next decision: drop the executed action, append 0, keep length H."""
    return np.append(np.asarray(plan, float)[1:], 0.0)


def run_open_loop(plant, task: Task, s0, steps: int, cfg: CEMConfig, seed=0, pushes=None) -> list[dict]:
    """Plan once from s0, execute the H actions in order, then apply action 0 until `steps`.

    `plant(s, a)` is the real system. `pushes` maps a step index to a vector that is added
    to the real next state of that step. Returns one dict per step with keys
    t, state (before the action), action, next_state. States are arrays, action a float.
    """
    s, pushes = np.asarray(s0, float), pushes or {}
    plan = plan_cem(task, s, np.zeros(cfg.horizon), cfg, np.random.default_rng(seed))
    log = []
    for t in range(steps):
        a = float(plan[t]) if t < cfg.horizon else 0.0
        nxt = plant(s, a) + pushes.get(t, 0.0)
        log.append({"t": t, "state": s, "action": a, "next_state": nxt})
        s = nxt
    return log


def run_mpc(plant, task: Task, s0, steps: int, cfg: CEMConfig, seed=0, pushes=None,
            offset_free: bool = False, warm_start: bool = True, late: int = 0,
            use_age: bool = False, clock=time.perf_counter) -> list[dict]:
    """Receding-horizon control. Plan at every step from the REAL state.

    Timing. The plan computed from the state at step t is ready `late` periods later, so
    step t executes an action of the plan made at step t - late. Before the first plan is
    ready the action is 0. With use_age=False the executed action is always the plan's first
    one. With use_age=True it is the one the plan intended for step t. Needs late < H.

    Offset-free. Keep a vector estimate of the model error, starting at 0. After each step
    set it to (observed next state) - task.model(state, executed action), and give it to
    the next plan as `offset`. With offset_free=False the estimate stays 0.

    Warm start. Start each CEM search from the previous plan, shifted. If warm_start is
    False, or on the first step, start from zeros.

    Returns the run_open_loop keys plus: plan_state (the state the newest plan started
    from), offset (the estimate used by the newest plan), plan_ms (measured with `clock`,
    which returns seconds; read it once before and once after planning).
    """
    if not 0 <= late < cfg.horizon:
        raise ValueError("late must be in [0, H)")
    rng, pushes = np.random.default_rng(seed), pushes or {}
    s = np.asarray(s0, float)
    offset, plans, log = np.zeros_like(s), [], []
    for t in range(steps):
        start = shift_plan(plans[-1]) if warm_start and plans else np.zeros(cfg.horizon)
        begin = clock()
        plans.append(plan_cem(task, s, start, cfg, rng, offset))
        plan_ms = (clock() - begin) * 1000
        a = float(plans[t - late][late if use_age else 0]) if t >= late else 0.0
        nxt = plant(s, a) + pushes.get(t, 0.0)
        log.append({"t": t, "state": s, "action": a, "next_state": nxt, "plan_state": s,
                    "offset": offset, "plan_ms": plan_ms})
        if offset_free:
            offset = nxt - task.model(s, a)
        s = nxt
    return log
