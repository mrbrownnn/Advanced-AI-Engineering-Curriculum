"""Provided. Synthetic requests with a skewed prefix distribution. Seeded."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Request:
    rid: int
    arrival_s: float
    prefix: int          # requests with the same id share the first prefix_tokens tokens
    prefix_tokens: int
    suffix_tokens: int   # never shared
    output_tokens: int


def zipf_shares(prefixes: int, skew: float) -> np.ndarray:
    """Traffic share of each prefix, proportional to 1 / rank**skew. skew 0 is uniform."""
    w = 1.0 / np.arange(1, prefixes + 1) ** skew
    return w / w.sum()


def make_trace(rate: float, duration_s: float, shares, seed: int, prefix_tokens=3000,
               suffix_tokens=500, output_tokens=100) -> list[Request]:
    """Poisson arrivals at `rate` requests/s. `shares` is the traffic share of each prefix."""
    rng = np.random.default_rng(seed)
    t, out = 0.0, []
    while True:
        t += rng.exponential(1 / rate)
        if t >= duration_s:
            return out
        out.append(Request(len(out), t, int(rng.choice(len(shares), p=shares)),
                           prefix_tokens, suffix_tokens, output_tokens))
