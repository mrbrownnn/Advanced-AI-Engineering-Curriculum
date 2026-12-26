"""Seeded synthetic traffic for both caches. Provided plumbing.

Prompts are lists of integer token ids; embeddings are random unit vectors. This
is a SIMULATION: no model, tokenizer or provider is involved.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

# Lesson 22.4 multipliers, relative to the base input price of one token.
WRITE_MULT, READ_MULT = 1.25, 0.10
# Toy latency model (milliseconds): NOT a measurement.
TTFT_BASE_MS, MS_PER_PROCESSED_TOKEN, MS_PER_READ_TOKEN = 80.0, 0.20, 0.02


@dataclass(frozen=True)
class PrefixRequest:
    at_s: float
    prompt: tuple[int, ...]     # the whole rendered prompt
    breakpoint: int             # tokens [0:breakpoint] are marked cacheable


def prefix_requests(layout: str, n: int = 2000, mean_gap_s: float = 60.0,
                    stable_len: int = 1024, suffix_len: int = 128, field_len: int = 16,
                    field_period_s: float | None = None, seed: int = 22) -> list[PrefixRequest]:
    """layout "dynamic_first" puts a changing field before the stable prefix,
    "stable_first" puts it after. field_period_s=None gives a new value on every
    request; 3600 gives a value that changes once an hour, and so on.
    The breakpoint always ends the stable block.
    """
    if layout not in ("dynamic_first", "stable_first"):
        raise ValueError(layout)
    rng = random.Random(seed)
    stable = tuple(range(1000, 1000 + stable_len))
    now, out = 0.0, []
    for i in range(n):
        now += rng.expovariate(1.0 / mean_gap_s)
        value = i if field_period_s is None else int(now // field_period_s)
        field = tuple(10_000_000 + value * 100 + j for j in range(field_len))
        suffix = tuple(rng.randrange(1, 900) for _ in range(suffix_len))
        if layout == "dynamic_first":
            out.append(PrefixRequest(now, field + stable + suffix, field_len + stable_len))
        else:
            out.append(PrefixRequest(now, stable + field + suffix, stable_len))
    return out


@dataclass(frozen=True)
class Query:
    at_s: float
    tenant: str
    intent: int
    vector: np.ndarray          # unit-length embedding of the user's text
    answer: int                 # the answer that is correct for this intent NOW
    model_correct: bool         # would a fresh generation be correct?
    paired: bool                # intent has a near-duplicate with a different answer


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def queries(n: int = 4000, seed: int = 22, paired_share: float = 0.2, mean_gap_s: float = 5.0,
            change_every_s: float = 4000.0, tenants: int = 2, noise: float = 0.35,
            success: float = 0.93) -> list[Query]:
    """40 ordinary intents and 10 pairs of near-duplicate intents ("cancel my order"
    / "cancel my plan"). Answers change over time, so an old cached answer can be
    stale. paired_share is the traffic share that hits the near-duplicate pairs:
    raising it is the distribution shift.
    """
    rng = np.random.default_rng(seed)
    dim = 64
    centres = [_unit(rng.normal(size=dim)) for _ in range(40)]
    for _ in range(10):
        base = _unit(rng.normal(size=dim))
        other = _unit(base + 0.42 * _unit(rng.normal(size=dim)))
        centres += [base, other]
    phase = rng.uniform(0, change_every_s, size=len(centres))
    now, out = 0.0, []
    for _ in range(n):
        now += rng.exponential(mean_gap_s)
        u_pair, u_intent, u_ok, u_tenant = rng.random(4)
        paired = u_pair < paired_share
        intent = 40 + int(u_intent * 20) if paired else int(u_intent * 40)
        vector = _unit(centres[intent] + noise * _unit(rng.normal(size=dim)))
        version = int((now + phase[intent]) // change_every_s)
        out.append(Query(float(now), f"tenant{int(u_tenant * tenants)}", intent, vector,
                         intent * 1000 + version, bool(u_ok < success), bool(paired)))
    return out
