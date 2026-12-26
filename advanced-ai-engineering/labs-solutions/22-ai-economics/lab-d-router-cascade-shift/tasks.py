"""Seeded synthetic tasks with paired outcomes. Provided plumbing.

This is a SIMULATION. Every task carries what each model WOULD do, so policies are
compared on the same items. No model is called; costs and latencies are invented.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Costs:
    """USD per task, SYNTHETIC (Lesson 22.5 values)."""
    weak: float = 0.0006
    verifier: float = 0.0002
    strong: float = 0.006
    router: float = 0.00002


@dataclass(frozen=True)
class Task:
    hard: bool
    weak_correct: bool
    strong_correct: bool
    verifier_u: float          # verifier accepts iff verifier_u < its accept probability
    t: float                   # accept probability if the weak answer is correct
    f: float                   # accept probability if the weak answer is wrong
    score: float               # router's estimate that the strong model is needed, in [0, 1]
    weak_s: float              # latency of each stage, seconds
    verifier_s: float
    strong_s: float


@dataclass(frozen=True)
class Mix:
    hard_share: float = 0.4
    weak_easy: float = 0.85
    weak_hard: float = 0.35
    strong_easy: float = 0.95
    strong_hard: float = 0.80
    t: float = 0.90
    f_easy: float = 0.15
    f_hard: float = 0.30       # assumption: the verifier is fooled more often on hard tasks
    score_noise: float = 0.18
    load: float = 0.0          # utilization in [0, 1); stretches latency by 1/(1-load)


def make_tasks(n: int = 4000, mix: Mix = Mix(), seed: int = 22) -> list[Task]:
    """Task i uses the same random draws under every mix."""
    out = []
    stretch = 1.0 / (1.0 - mix.load)
    for i in range(n):
        r = random.Random(seed * 1_000_003 + i)
        hard = r.random() < mix.hard_share
        u_weak, u_strong, u_ver, z = r.random(), r.random(), r.random(), r.gauss(0, 1)
        lat = [r.lognormvariate(0, 0.35) for _ in range(3)]
        score = min(1.0, max(0.0, (0.65 if hard else 0.30) + mix.score_noise * z))
        out.append(Task(
            hard=hard,
            weak_correct=u_weak < (mix.weak_hard if hard else mix.weak_easy),
            strong_correct=u_strong < (mix.strong_hard if hard else mix.strong_easy),
            verifier_u=u_ver, t=mix.t, f=mix.f_hard if hard else mix.f_easy, score=score,
            weak_s=0.6 * lat[0] * stretch, verifier_s=0.2 * lat[1] * stretch,
            strong_s=1.4 * lat[2] * stretch))
    return out
