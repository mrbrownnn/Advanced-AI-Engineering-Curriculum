"""Open-loop, first-come-first-served, multi-server queue on a simulated clock (ms).

Plumbing, not an exercise. Arrivals do not wait for earlier answers (open loop).
A request times out `timeout_ms` after it arrives. A client may also cancel earlier. If the
request is still queued then, it leaves without using a server. If it is being served, the
server finishes the work anyway, but the client has already gone.
"""
from __future__ import annotations

import heapq

import numpy as np


def poisson_arrivals(rate_per_s, n, seed, burst_every=0, burst_size=0):
    """n arrival times in ms. With bursts, every `burst_every`-th arrival brings
    `burst_size` extra requests at the same instant (total stays n)."""
    rng = np.random.default_rng(seed)
    out, t, i = [], 0.0, 0
    while len(out) < n:
        t += rng.exponential(1000.0 / rate_per_s)
        i += 1
        out += [t] * (1 + (burst_size if burst_every and i % burst_every == 0 else 0))
    return out[:n]


def simulate(arrivals_ms, service_ms, servers=1, timeout_ms=float("inf"), cancel_ms=None):
    """One dict per request, in arrival order:
    {i, arrival, queue_ms, service_ms, latency_ms, status, gave_up_ms}
    status "ok": latency_ms is what the client saw, gave_up_ms is None. status "timeout" or
    "cancelled": the client saw no answer; latency_ms is None and gave_up_ms is how long it
    waited. cancel_ms: optional, one entry per request, ms until the client cancels or None."""
    free = [0.0] * servers
    heapq.heapify(free)
    out = []
    for i, (a, s) in enumerate(zip(arrivals_ms, service_ms)):
        start = max(a, free[0])
        cancel = None if cancel_ms is None else cancel_ms[i]
        patience = timeout_ms if cancel is None else min(cancel, timeout_ms)
        gone = "timeout" if patience == timeout_ms else "cancelled"
        rec = {"i": i, "arrival": a, "queue_ms": start - a, "service_ms": float(s),
               "latency_ms": None, "status": gone, "gave_up_ms": patience}
        if start - a >= patience:                # left the queue, no server time used
            rec.update(queue_ms=patience, service_ms=0.0)
        else:
            heapq.heapreplace(free, start + s)
            if start + s - a <= patience:
                rec.update(latency_ms=start + s - a, status="ok", gave_up_ms=None)
        out.append(rec)
    return out
