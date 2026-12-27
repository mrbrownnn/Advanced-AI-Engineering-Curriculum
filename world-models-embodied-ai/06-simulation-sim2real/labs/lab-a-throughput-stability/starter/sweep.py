"""Throughput accounting and the instability search (Lesson WM6.1). You write the TODOs. Times are seconds."""
from __future__ import annotations

import math
import time

STAGES = ("observe", "policy", "physics", "reset")


def decimation(control_period: float, dt: float) -> int:
    """Physics steps per policy action. ValueError unless the period is a whole number of steps
    (allow for floating-point rounding)."""
    raise NotImplementedError("HINT: 0.02 / 0.005 is not exactly 4 in floating point.")


def rho(n_envs: int, control_period: float, t_b: float) -> float:
    """Simulated robot-seconds per wall-clock second."""
    raise NotImplementedError("HINT: one batched step advances every environment by one control period.")


def time_stages(scene, policy, steps: int, warmup: int = 2, clock=time.perf_counter) -> dict:
    """Mean seconds per batched policy step for each stage in STAGES.

    One step is: obs = scene.observe(); action = policy(obs); scene.physics(action);
    scene.reset_done(). Run `warmup` steps first and leave them out of the result.
    Every second between the first and the last clock reading belongs to some stage.
    """
    raise NotImplementedError("HINT: five clock readings bracket four stages.")


def knee(ns, rhos, min_slope: float = 0.5):
    """First N in ns from which growth is no longer near linear, or None.

    Growth between neighbours is the slope of log(rho) against log(N): 1 is linear,
    0 is flat. Return the left N of the first pair whose slope is below min_slope.
    """
    raise NotImplementedError("HINT: compare neighbours on log axes, not differences of rho.")


def find_instability_dt(is_unstable, low: float, high: float, rel_tol: float = 1e-3) -> float:
    """Bisect for the timestep where is_unstable(dt) turns True.

    Needs is_unstable(low) False and is_unstable(high) True, otherwise ValueError: a
    search that never saw both sides has found nothing. Return a dt that was seen to be
    unstable, at most rel_tol (relative) above one seen to be stable.
    """
    raise NotImplementedError("HINT: check both ends before you trust the middle.")


def integrator_energy(e_start: float, e_end: float, actuator_work: float, damping_loss: float) -> float:
    """Joules that no physical term explains: positive means the integrator created energy.

    damping_loss is the energy taken out by contact damping, as a number >= 0.
    """
    raise NotImplementedError("HINT: list every physical way energy enters or leaves. What remains?")
