"""One observation window of synthetic requests. Provided plumbing.

The ledger (all arrays, index = request) is the ground truth at ingress. A sampler only
learns about a request when its spans end; a crashed worker never ends any span.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    arrival: np.ndarray    # s, sorted
    duration: np.ndarray   # s until the spans end
    failed: np.ndarray     # bool, the request failed (includes crashed)
    crashed: np.ndarray    # bool, the worker died: no span ever ends


def make_window(n: int = 10_000, fail_prob: float = 0.004, crash_rate: float = 0.0,
                burst_factor: float = 1.0, burst_fail_prob: float | None = None,
                seed: int = 0) -> Window:
    """About 100 req/s. In the middle tenth of the requests the arrival rate is multiplied
    by burst_factor. If burst_fail_prob is given, those requests fail with that probability.
    Failures are slower (2-8 s) than successes (0.1-1 s): many are timeouts."""
    rng = np.random.default_rng(seed)
    in_burst = np.zeros(n, bool)
    in_burst[int(0.45 * n):int(0.55 * n)] = True
    gaps = rng.exponential(0.01, n)
    gaps[in_burst] /= burst_factor
    p = np.full(n, fail_prob)
    if burst_fail_prob is not None:
        p[in_burst] = burst_fail_prob
    failed = rng.random(n) < p
    crashed = rng.random(n) < crash_rate
    failed |= crashed
    duration = np.where(failed, rng.uniform(2.0, 8.0, n), rng.uniform(0.1, 1.0, n))
    return Window(np.cumsum(gaps), duration, failed, crashed)
