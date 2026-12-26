"""Per-minute synthetic service with a fault schedule. Provided plumbing.

Everything is counted in the minute it HAPPENS. A request that times out is offered in one
minute and reaches its terminal state TIMEOUT_MIN minutes later. A quality label for a
completed response arrives LABEL_DELAY_MIN minutes later.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TIMEOUT_MIN = 10
SLOW_MIN = 2
LABEL_DELAY_MIN = 60
FAULT_START = 420
FAULT_END = 600
MINUTES = 720
FAULTS = ("none", "provider_error", "timeout", "rejection", "stall", "exporter_loss",
          "quality_regression")


@dataclass
class Minute:
    offered: int = 0             # ingress
    rejected: int = 0            # terminal states reached in this minute
    ok: int = 0                  # completed and within latency
    slow: int = 0                # completed but over the latency limit
    error: int = 0
    timeout: int = 0
    cancelled: int = 0
    exported: int = 0            # terminal spans that reached the backend
    exported_error: int = 0      # of those, spans with error status
    exporter_dropped: int = 0
    labels: int = 0              # quality labels that matured
    labels_bad: int = 0
    unfinished: int = 0          # in flight at the end of this minute


def simulate(fault: str = "none", seed: int = 0, rate: float = 200.0,
             profile: str = "steady", minutes: int = MINUTES) -> list:
    """profile "steady": Poisson(rate) requests each minute.
    profile "bursty": every 5th minute a big batch (5 x rate); in the other minutes only a
    few requests (about rate / 40), from a client whose requests fail 25% of the time."""
    if fault not in FAULTS:
        raise ValueError(fault)
    rng = np.random.default_rng(seed)
    out = [Minute() for _ in range(minutes + TIMEOUT_MIN + LABEL_DELAY_MIN + 1)]
    for t in range(minutes):
        on = FAULT_START <= t < FAULT_END
        base_error = 0.002
        if profile == "bursty":
            big = t % 5 == 0
            n = int(rng.poisson(rate * 5 if big else rate / 40))
            base_error = 0.002 if big else 0.25
        else:
            n = int(rng.poisson(rate))
        m = out[t]
        m.offered += n
        rejected = int(rng.binomial(n, 0.30 if on and fault == "rejection" else 0.0))
        m.rejected += rejected
        n -= rejected
        cancelled, rest = _take(rng, n, 0.002)
        _finish(rng, out[t], "cancelled", cancelled, fault, on)
        timeouts, rest = _take(rng, rest, 0.30 if on and fault == "timeout" else 0.0005)
        _finish(rng, out[t + TIMEOUT_MIN], "timeout", timeouts, fault, on)
        errors, rest = _take(rng, rest, 0.30 if on and fault == "provider_error" else base_error)
        _finish(rng, out[t], "error", errors, fault, on)
        slow, ok = _take(rng, rest, 0.30 if on and fault == "stall" else 0.001)
        _finish(rng, out[t + SLOW_MIN], "slow", slow, fault, on)
        _finish(rng, out[t], "ok", ok, fault, on)
        bad_p = 0.30 if on and fault == "quality_regression" else 0.002
        later = out[t + LABEL_DELAY_MIN]
        later.labels += ok
        later.labels_bad += int(rng.binomial(ok, bad_p))
    inflight = 0
    for m in out[:minutes]:
        inflight += m.offered - (m.rejected + m.ok + m.slow + m.error + m.timeout + m.cancelled)
        m.unfinished = inflight
    return out[:minutes]


def _take(rng, n, p):
    k = int(rng.binomial(n, p))
    return k, n - k


def _finish(rng, m, state, count, fault, on):
    setattr(m, state, getattr(m, state) + count)
    lost = int(rng.binomial(count, 0.5)) if on and fault == "exporter_loss" else 0
    m.exporter_dropped += lost
    m.exported += count - lost
    if state in ("error", "timeout"):
        m.exported_error += count - lost
