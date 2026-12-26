"""Reference: logging, four attribution methods, and their evaluation."""
from __future__ import annotations

import math
from dataclasses import dataclass

from env import Env, Judge, Trajectory


@dataclass(frozen=True)
class Blame:
    step: int | None
    calls: int
    conclusive: bool = True


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    p = k / n
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return (mid - half) / scale, (mid + half) / scale


def log_rows(traj: Trajectory) -> list[dict]:
    outputs = traj.outputs
    return [{"task_id": traj.task_id, "agent_id": traj.agents[i], "step_id": i,
             "input": outputs[i - 1] if i else traj.start, "output": outputs[i]}
            for i in range(traj.length)]


def all_at_once(traj: Trajectory, judge: Judge) -> Blame:
    scores = judge.score_all(traj)
    return Blame(max(range(len(scores)), key=scores.__getitem__), 1)


def step_by_step(traj: Trajectory, judge: Judge) -> Blame:
    for i in range(traj.length):
        if judge.is_error(traj, i):
            return Blame(i, i + 1)
    return Blame(None, traj.length)


def binary_search(traj: Trajectory, judge: Judge) -> Blame:
    lo, hi, calls = 0, traj.length, 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if judge.in_first_half(traj, lo, mid, hi) else (mid, hi)
        calls += 1
    return Blame(lo, calls)


def replay(traj: Trajectory, env: Env, repeats: int = 3) -> Blame:
    calls, conclusive = 0, True
    for step in range(traj.length):
        results = [env.rerun(traj, step, nonce) for nonce in range(repeats)]
        calls += repeats
        conclusive &= len(set(results)) == 1
        if sum(results) * 2 > repeats:
            return Blame(step, calls, conclusive)
    return Blame(None, calls, conclusive)


def evaluate(trajectories, blames, env: Env) -> dict:
    if not trajectories or len(trajectories) != len(blames):
        raise ValueError("one blame per trajectory")
    n = len(trajectories)
    steps = sum(b.step == t.decisive for t, b in zip(trajectories, blames))
    agents = sum(b.step is not None and t.agents[b.step] == t.agents[t.decisive]
                 for t, b in zip(trajectories, blames))
    fixed = sum(b.step is not None and env.rerun(t, b.step, nonce=1000)
                for t, b in zip(trajectories, blames))
    return {"n": n, "step_accuracy": steps / n, "step_ci": wilson(steps, n),
            "agent_accuracy": agents / n, "agent_ci": wilson(agents, n),
            "symptom_blamed": sum(t.symptom is not None and b.step == t.symptom
                                  for t, b in zip(trajectories, blames)) / n,
            "calls": sum(b.calls for b in blames) / n,
            "fix_success": fixed / n,
            "inconclusive": sum(not b.conclusive for b in blames) / n}
