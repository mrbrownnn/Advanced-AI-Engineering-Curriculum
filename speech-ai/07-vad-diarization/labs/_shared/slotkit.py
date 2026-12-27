"""Provided for LAB E. Simulated output of a streaming diarizer with a fixed number of slots.

The simulator keeps one cached voice per slot. A new turn goes to the slot whose voice is
similar enough, else to the next unused slot. When no slot is unused, it goes to the most
similar slot that is silent at that moment. That is the slot reuse of Lesson 7.5. When every
slot is busy the turn is lost. No audio, no network, and not a model of Sortformer's accuracy.
Frames are 0.1 s.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

FRAME, DIM, SLOTS = 0.1, 16, 4
FRAME_NOISE = 2.5            # noise of one frame's vector, relative to a speaker vector
SAME = 0.55                  # the simulator's own cosine for "this slot already knows the voice"


@dataclass(frozen=True)
class Run:
    """One uninterrupted stretch of activity in one slot. This is all that a linker sees."""
    slot: int
    start: int               # frame
    end: int                 # frame, exclusive
    vector: np.ndarray       # unit vector: mean voice over the run


def conversation(seed, speakers: int, seconds: float = 240.0, short: bool = False):
    """[(speaker, start frame, end frame)], sorted by start. New speakers arrive in order.

    Two people may overlap, but nobody overlaps with themselves.
    """
    rng = np.random.default_rng((seed, speakers, int(short)))
    out, at, last = [], 5, -1
    total = round(seconds / FRAME)
    while at < total - 10:
        fresh = len({t[0] for t in out})
        who = fresh if fresh < speakers and rng.random() < 0.5 else int(rng.choice([k for k in range(max(fresh, 2)) if k != last and k < speakers]))
        at = max([at] + [t[2] + 3 for t in out if t[0] == who])
        length = rng.uniform(4, 12) if short or rng.random() < 0.25 else rng.uniform(15, 80)
        out.append((who, at, min(total, at + int(length))))
        last = who
        at = max(at + 3, out[-1][2] + int(rng.uniform(-10, 0) if rng.random() < 0.35 else rng.uniform(2, 9)))
    return out, total


def stream(turns, total: int, seed, slots: int = SLOTS):
    """Simulate the diarizer. Return (reference [total, S], slot activity [total, slots], runs)."""
    rng = np.random.default_rng((seed, 77))
    voices = rng.normal(size=(max(t[0] for t in turns) + 1, DIM))
    ref = np.zeros((total, len(voices)), bool)
    active, heard = np.zeros((total, slots), bool), np.zeros((total, slots, DIM))
    cache, known, busy = np.zeros((slots, DIM)), 0, np.zeros(slots, int)
    for who, a, b in turns:
        ref[a:b, who] = True
        a, b = max(0, a + int(rng.integers(0, 3))), min(total, b + int(rng.integers(-1, 3)))   # small activity errors
        if b - a < 2:
            continue
        frames = voices[who] + FRAME_NOISE * rng.normal(size=(b - a, DIM))
        v = frames.mean(0) / np.linalg.norm(frames.mean(0))
        norm = np.linalg.norm(cache, axis=1)
        cos = np.where(norm > 0, cache @ v / np.maximum(norm, 1e-9), -2.0)
        cos[busy > a] = -3.0
        slot = int(cos.argmax())
        if cos[slot] < SAME and known < slots:
            slot, known = known, known + 1
        elif cos[slot] == -3.0:
            continue
        cache[slot] = 0.8 * cache[slot] + frames.mean(0) * min(1.0, (b - a) / 20)
        busy[slot] = b
        active[a:b, slot], heard[a:b, slot] = True, frames
    runs = []
    for s in range(slots):
        edge = np.flatnonzero(np.diff(np.r_[False, active[:, s], False]))
        for a, b in zip(edge[::2], edge[1::2]):
            v = heard[a:b, s].mean(0)
            runs.append(Run(s, int(a), int(b), v / np.linalg.norm(v)))
    return ref, active, sorted(runs, key=lambda r: (r.start, r.slot))


def components(ref, hyp) -> dict:
    """{"miss", "fa", "confusion", "total"} in speaker-seconds, one label mapping per session."""
    rows, cols = linear_sum_assignment(-(ref.T.astype(int) @ hyp))
    correct = (ref[:, rows] & hyp[:, cols]).sum(1)
    n, m = ref.sum(1), hyp.sum(1)
    out = {"miss": np.maximum(0, n - m), "fa": np.maximum(0, m - n), "confusion": np.minimum(n, m) - correct, "total": n}
    return {k: float(v.sum() * FRAME) for k, v in out.items()}
