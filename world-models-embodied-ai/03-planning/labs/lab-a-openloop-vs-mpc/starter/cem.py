"""Sampling optimizers over action sequences (Lesson WM3.2). You write the TODOs.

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
    raise NotImplementedError("HINT: loop over time, not over plans. How many times is stage_cost called, and on which states?")


def cem_update(plans, costs, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(mean, population std) over the k cheapest plans, each of shape (H,)."""
    raise NotImplementedError("HINT: time steps are fitted separately. Lower cost is better.")


def mppi_weights(costs, lam: float) -> np.ndarray:
    """MPPI weights, shape (N,). They sum to 1 for any finite costs, however large."""
    raise NotImplementedError("HINT: which constant can you subtract from every cost without changing the ratio?")


def plan_cem(task: Task, s0, mean, cfg: CEMConfig, rng, offset=0.0) -> np.ndarray:
    """Run cfg.iterations CEM iterations from `mean` (shape (H,)) and return the final mean.

    Each iteration samples cfg.samples plans from N(mean, std), clips them to
    [-a_max, a_max], scores them with rollout_costs, and refits. The std starts at
    cfg.std0 and is never below cfg.std_min.
    """
    raise NotImplementedError("HINT: score the clipped actions, because those are the ones that will be executed.")
