"""Throughput accounting and the instability search (Lesson WM6.1). Times are seconds."""
from __future__ import annotations

import math
import time

STAGES = ("observe", "policy", "physics", "reset")


def decimation(control_period: float, dt: float) -> int:
    """Physics steps per policy action. ValueError unless the period is a whole number of steps
    (allow for floating-point rounding)."""
    d = round(control_period / dt)
    if d < 1 or not math.isclose(d * dt, control_period, rel_tol=1e-6):
        raise ValueError(f"control period {control_period} is not a multiple of dt {dt}")
    return d


def rho(n_envs: int, control_period: float, t_b: float) -> float:
    """Simulated robot-seconds per wall-clock second."""
    return n_envs * control_period / t_b


def time_stages(scene, policy, steps: int, warmup: int = 2, clock=time.perf_counter) -> dict:
    """Mean seconds per batched policy step for each stage in STAGES.

    One step is: obs = scene.observe(); action = policy(obs); scene.physics(action);
    scene.reset_done(). Run `warmup` steps first and leave them out of the result.
    Every second between the first and the last clock reading belongs to some stage.
    """
    total = dict.fromkeys(STAGES, 0.0)
    for i in range(warmup + steps):
        t = [clock()]
        obs = scene.observe()
        t.append(clock())
        action = policy(obs)
        t.append(clock())
        scene.physics(action)
        t.append(clock())
        scene.reset_done()
        t.append(clock())
        if i >= warmup:
            for name, a, b in zip(STAGES, t, t[1:]):
                total[name] += b - a
    return {name: s / steps for name, s in total.items()}


def knee(ns, rhos, min_slope: float = 0.5):
    """First N in ns from which growth is no longer near linear, or None.

    Growth between neighbours is the slope of log(rho) against log(N): 1 is linear,
    0 is flat. Return the left N of the first pair whose slope is below min_slope.
    """
    for n0, n1, r0, r1 in zip(ns, ns[1:], rhos, rhos[1:]):
        if math.log(r1 / r0) / math.log(n1 / n0) < min_slope:
            return n0
    return None


def find_instability_dt(is_unstable, low: float, high: float, rel_tol: float = 1e-3) -> float:
    """Bisect for the timestep where is_unstable(dt) turns True.

    Needs is_unstable(low) False and is_unstable(high) True, otherwise ValueError: a
    search that never saw both sides has found nothing. Return a dt that was seen to be
    unstable, at most rel_tol (relative) above one seen to be stable.
    """
    if is_unstable(low) or not is_unstable(high):
        raise ValueError("the bracket must be stable at low and unstable at high")
    while high / low - 1 > rel_tol:
        mid = math.sqrt(low * high)
        low, high = (low, mid) if is_unstable(mid) else (mid, high)
    return high


def integrator_energy(e_start: float, e_end: float, actuator_work: float, damping_loss: float) -> float:
    """Joules that no physical term explains: positive means the integrator created energy.

    damping_loss is the energy taken out by contact damping, as a number >= 0.
    """
    return e_end - e_start - actuator_work + damping_loss
