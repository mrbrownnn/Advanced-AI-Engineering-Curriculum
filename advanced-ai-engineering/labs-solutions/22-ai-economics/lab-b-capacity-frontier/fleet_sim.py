"""A toy replica fleet with simulated time. Provided plumbing; nothing to implement.

This is a SIMULATION: a FIFO queue with `slots` parallel slots per replica and
lognormal service times. It preserves one mechanism, that latency climbs steeply
before throughput peaks. It measures nothing about any real model server.
"""
from __future__ import annotations

import heapq
import random


def simulate(rate: float, replicas: int = 1, n: int = 4000, seed: int = 22,
             slots: int = 8, mean_service_s: float = 3.2, sigma: float = 0.5) -> list[float]:
    """Latency in seconds (queue + service) of n tasks arriving as Poisson(rate tasks/s)."""
    if rate <= 0 or replicas < 1:
        raise ValueError("rate must be > 0 and replicas >= 1")
    arrivals, services = random.Random(seed), random.Random(seed + 1)
    mu = -sigma * sigma / 2
    free = [0.0] * (replicas * slots)
    heapq.heapify(free)
    now, out = 0.0, []
    for _ in range(n):
        now += arrivals.expovariate(1.0) / rate
        start = max(now, heapq.heappop(free))
        end = start + mean_service_s * services.lognormvariate(mu, sigma)
        heapq.heappush(free, end)
        out.append(end - now)
    return out
