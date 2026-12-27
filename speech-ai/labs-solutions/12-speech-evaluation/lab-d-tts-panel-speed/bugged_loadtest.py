"""Load test of a TTS server on a simulated clock. Nothing sleeps.

One worker serves requests in order of arrival. When it is free it takes up to `max_batch` waiting
requests. If fewer are waiting it holds the batch open until it is full or until `window_s` has
passed since the first of them arrived. A batch takes BASE_S + PER_AUDIO_S * (total audio seconds).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASE_S, PER_AUDIO_S = 0.25, 0.02          # assumed costs, not measurements


@dataclass(frozen=True)
class Served:
    arrival_s: float
    finish_s: float
    batch: int                            # number of requests in its batch
    latency_s: float | None               # what the client experienced; None after a timeout


@dataclass(frozen=True)
class Result:
    served: list
    audio_s: float
    busy_s: float                         # time the worker spent on batches


def poisson_arrivals(rate_per_s: float, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(arrival times, audio seconds per request)."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(1 / rate_per_s, n)), rng.uniform(2, 8, n)


def run(arrivals, audio, max_batch: int = 1, window_s: float = 0.0, timeout_s: float = 10.0) -> Result:
    served, busy, free, i = [], 0.0, 0.0, 0
    while i < len(arrivals):
        close = max(free, arrivals[i] + window_s)
        j = i + 1
        while j < len(arrivals) and j - i < max_batch and arrivals[j] <= close:
            j += 1
        start = max(free, arrivals[j - 1]) if j - i == max_batch else close
        cost = BASE_S + PER_AUDIO_S * float(sum(audio[i:j]))
        free, busy = start + cost, busy + cost
        for k in range(i, j):
            took = free - arrivals[k]
            served.append(Served(float(arrivals[k]), float(free), j - i, float(took) if took <= timeout_s else None))
        i = j
    return Result(served, float(sum(audio)), float(busy))
