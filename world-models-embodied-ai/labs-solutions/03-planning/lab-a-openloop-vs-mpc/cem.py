"""Sampling optimizers over action sequences (Lesson WM3.2).

A plan is an array of H actions. A batch of plans has shape (N, H). Costs: lower is better.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plants import Task


@dataclass(frozen=True)
class CEMConfig:
    horizon: int = 15       # H
    samples: int = 200      # N, sequences per iteration
    elites: int = 20        # K
    iterations: int = 10    # I
    std0: float = 0.1       # starting std of every action, at every decision
    std_min: float = 0.005  # floor, so the spread never collapses


def rollout_costs(task: Task, s0, plans, offset=0.0) -> np.ndarray:
    """Predicted cost of each plan, shape (N,).

    Every plan starts at s0, shape (d,). The planner predicts
    s_{t+1} = task.model(s_t, a_t) + offset. The cost is the stage cost of
    (s_t, a_t) for t = 0..H-1 plus the terminal cost of s_H. No discount.
    """
    plans = np.asarray(plans, float)
    states = np.repeat(np.asarray(s0, float)[None, :], len(plans), axis=0)
    total = np.zeros(len(plans))
    for t in range(plans.shape[1]):
        total += task.stage_cost(states, plans[:, t])
        states = task.model(states, plans[:, t]) + offset
    return total + task.terminal_cost(states)


def cem_update(plans, costs, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(mean, population std) over the k cheapest plans, each of shape (H,)."""
    best = np.asarray(plans, float)[np.argsort(costs, kind="stable")[:k]]
    return best.mean(axis=0), best.std(axis=0)


def mppi_weights(costs, lam: float) -> np.ndarray:
    """MPPI weights, shape (N,). They sum to 1 for any finite costs, however large."""
    costs = np.asarray(costs, float)
    w = np.exp(-(costs - costs.min()) / lam)
    return w / w.sum()


def plan_cem(task: Task, s0, mean, cfg: CEMConfig, rng, offset=0.0) -> np.ndarray:
    """Run cfg.iterations CEM iterations from `mean` (shape (H,)) and return the final mean.

    Each iteration samples cfg.samples plans from N(mean, std), clips them to
    [-a_max, a_max], scores them with rollout_costs, and refits. The std starts at
    cfg.std0 and is never below cfg.std_min.
    """
    mean, std = np.array(mean, float), np.full(cfg.horizon, cfg.std0)
    for _ in range(cfg.iterations):
        plans = mean + std * rng.standard_normal((cfg.samples, cfg.horizon))
        plans = np.clip(plans, -task.a_max, task.a_max)
        mean, std = cem_update(plans, rollout_costs(task, s0, plans, offset), cfg.elites)
        std = np.maximum(std, cfg.std_min)
    return mean
