"""Greedy RNN-T and TDT decoding, call counts, and the TDT recursion (Lesson 5.5)."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np


class Step(NamedTuple):
    t: int
    token: int
    advance: int


def head_kind(width: int, vocab: int, n_durations: int) -> str:
    if width == vocab + 1:
        return "rnnt"
    if width == vocab + 1 + n_durations:
        return "tdt"
    raise ValueError(f"joint width {width} fits neither {vocab + 1} (RNN-T) nor {vocab + 1 + n_durations} (TDT)")


def rnnt_greedy(joint, n_frames: int, vocab: int, max_symbols: int = 5) -> list[Step]:
    steps, out = [], []
    for t in range(n_frames):
        for _ in range(max_symbols):
            logits = joint(t, out)
            if len(logits) != vocab + 1:
                raise ValueError(f"RNN-T needs {vocab + 1} logits, got {len(logits)}")
            k = int(np.argmax(logits))
            steps.append(Step(t, k, int(k == vocab)))
            if k == vocab:
                break
            out.append(k)
    return steps


def tdt_greedy(joint, n_frames: int, vocab: int, durations, max_symbols: int = 5) -> list[Step]:
    steps, out, t, stuck = [], [], 0, 0
    while t < n_frames:
        logits = joint(t, out)
        if len(logits) != vocab + 1 + len(durations):
            raise ValueError(f"TDT needs {vocab + 1 + len(durations)} logits, got {len(logits)}")
        k = int(np.argmax(logits[:vocab + 1]))
        d = int(durations[int(np.argmax(logits[vocab + 1:]))])
        stuck = stuck + 1 if d == 0 else 0
        if d == 0 and (k == vocab or stuck == max_symbols):
            d, stuck = 1, 0
        if k != vocab:
            out.append(k)
        steps.append(Step(t, k, d))
        t += d
    return steps


def tokens_of(steps, vocab: int) -> list[int]:
    return [s.token for s in steps if s.token != vocab]


def rnnt_calls(t: int, u: int) -> int:
    return t + u


def tdt_min_calls(t: int, u: int, d_max: int) -> int:
    return max(u, math.ceil(t / d_max))


def batched_calls(traces, rule: str) -> int:
    if rule == "independent":
        return max(len(steps) for steps in traces)
    if rule != "lockstep":
        raise ValueError(rule)
    need: dict[int, int] = {}
    for steps in traces:
        here: dict[int, int] = {}
        for s in steps:
            here[s.t] = here.get(s.t, 0) + 1
        for t, n in here.items():
            need[t] = max(need.get(t, 0), n)
    return sum(need.values())


def tdt_log_likelihood(token_lp, duration_lp, targets, durations) -> float:
    n, blank = token_lp.shape[0], token_lp.shape[2] - 1
    a = np.full((n + 1, len(targets) + 1), -np.inf)
    a[0, 0] = 0.0
    for t in range(n):
        for u in range(len(targets) + 1):
            for i, d in enumerate(durations):
                if t + d > n:
                    continue
                arc = a[t, u] + duration_lp[t, u, i]
                if d > 0:
                    a[t + d, u] = np.logaddexp(a[t + d, u], arc + token_lp[t, u, blank])
                if u < len(targets):
                    a[t + d, u + 1] = np.logaddexp(a[t + d, u + 1], arc + token_lp[t, u, targets[u]])
    return float(a[n, len(targets)])
