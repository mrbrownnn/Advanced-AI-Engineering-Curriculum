"""Logging, four attribution methods, and their evaluation. You write these.

A method may read the log, call the judge or the replay environment. It must never read
`traj.decisive` or `traj.symptom`: those are the answer key.
"""
from __future__ import annotations

from dataclasses import dataclass

from env import Env, Judge, Trajectory


@dataclass(frozen=True)
class Blame:
    step: int | None          # None: the method could not name a step
    calls: int                # judge or replay calls used
    conclusive: bool = True   # False: repeated replays of a candidate disagreed


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval (Lesson 37.6). ValueError unless n > 0 and 0 <= k <= n."""
    raise NotImplementedError("HINT: the centre is pulled toward one half")


def log_rows(traj: Trajectory) -> list[dict]:
    """One dict per step with keys task_id, agent_id, step_id, input, output.

    step_id is the position (from 0); input is the previous step's logged output, or
    traj.start for step 0.
    """
    raise NotImplementedError("HINT: stable ids for task, agent and step")


def all_at_once(traj: Trajectory, judge: Judge) -> Blame:
    """One reading of the whole log: blame the most suspicious step."""
    raise NotImplementedError("HINT: one call")


def step_by_step(traj: Trajectory, judge: Judge) -> Blame:
    """Walk from step 0 and blame the first step the judge flags. None if it flags none.
    Stop calling once it has flagged."""
    raise NotImplementedError("HINT: the decisive error is the EARLIEST one")


def binary_search(traj: Trajectory, judge: Judge) -> Blame:
    """Halve [0, length) until one step is left. mid = (lo + hi) // 2."""
    raise NotImplementedError("HINT: one judge call per halving")


def replay(traj: Trajectory, env: Env, repeats: int = 3) -> Blame:
    """Counterfactual replay. For each step from 0: rerun it `repeats` times (nonces
    0..repeats-1) and blame the first step where a strict majority of reruns succeeds.
    conclusive=False if the reruns of any step tried did not all agree.
    """
    raise NotImplementedError("HINT: which single step, run again, turns failure into success?")


def evaluate(trajectories, blames, env: Env) -> dict:
    """Score one method. Keys:

    n, step_accuracy, step_ci, agent_accuracy, agent_ci (Wilson), symptom_blamed (share that
    blamed the symptom step), calls (mean), fix_success (share where env.rerun(traj,
    blamed_step, nonce=1000) succeeds), inconclusive (share). A None step is wrong at both
    levels. ValueError for empty or mismatched lists.
    """
    raise NotImplementedError("HINT: the agent is right when it owns the decisive step")
