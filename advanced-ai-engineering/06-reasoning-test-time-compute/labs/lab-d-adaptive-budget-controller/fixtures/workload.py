"""Synthetic request log for Lab D. A simulation, not a trace of a real service.

Every request carries the outcome of EVERY strategy, so any policy can be replayed on the
same requests. Real logs hold only the outcome of the strategy that ran.

Outcomes come from small mechanisms: a hidden hardness sets the accuracy of one attempt;
parallel strategies draw votes and take a plurality; search draws four attempts and lets a
noisy verifier pick one; sequential work can repair a wrong answer or spoil a right one.
Hidden hardness is kept in Request.hidden, for the final analysis only.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

STRATEGIES = ("direct", "sequential", "parallel3", "parallel6", "search4")
ORCHESTRATION_S = 0.05
DECISION_MS = 5.0     # the router must decide this long after arrival

# What the logging team wrote down about each feature. available_ms is relative to arrival.
FEATURES = [
    {"name": "prompt_tokens", "available_ms": 0.0, "derived_from": ["request_text"]},
    {"name": "hardness_proxy", "available_ms": 3.0, "derived_from": ["request_text", "proxy_model"]},
    {"name": "catalog_tag", "available_ms": 1.0, "derived_from": ["catalog_build"]},
    {"name": "draft_agreement", "available_ms": 900.0, "derived_from": ["draft_samples"]},
    {"name": "final_score", "available_ms": 1500.0, "derived_from": ["own_verifier_score"]},
]
# How the non-root sources were produced.
LINEAGE = {
    "proxy_model": ["past_labels"],
    "catalog_build": ["request_text", "nightly_grades"],
    "nightly_grades": ["own_outcome"],
    "draft_samples": ["request_text"],
}
# Root sources. past_labels are labels of OTHER, earlier requests.
ALLOWED_ROOTS = frozenset({"request_text", "past_labels"})
FORBIDDEN_ROOTS = frozenset({"own_label", "own_outcome", "own_verifier_score"})


@dataclass(frozen=True)
class Outcome:
    correct: bool
    branches: tuple[float, ...]    # accelerator-seconds of each generation branch
    verifier_s: float              # one verifier pass after the join, 0 if none


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_s: float
    group: str                     # protected subgroup, "g0" or "g1"
    features: dict
    outcomes: dict                 # strategy -> Outcome
    hidden: dict                   # {"hardness"}; not available to any policy


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _vote(rng, p, k):
    votes = []
    for u in rng.random(k):
        votes.append("gold" if u < p else ("w0" if u < p + (1 - p) * 0.4 else f"w{1 + int(rng.integers(5))}"))
    counts = Counter(votes)
    return max(counts, key=counts.__getitem__) == "gold"


def make_requests(n: int, seed: int, *, rate_rps: float = 1.0, burst: bool = False,
                  shifted: bool = False) -> list[Request]:
    """burst: same mean rate, but all arrivals squeezed into the first quarter of each minute.
    shifted: a later period in which the text style changed, so the proxy reads differently."""
    rng = np.random.default_rng([seed, 668])
    t, out = 0.0, []
    for i in range(n):
        t += rng.exponential(1 / rate_rps)
        group = "g1" if rng.random() < 0.25 else "g0"
        hard = float(rng.beta(2.0, 2.5))
        p1 = float(_sigmoid(2.8 - 6.0 * hard))
        dur = lambda k, m=1.0: tuple(float(x) for x in m * rng.lognormal(-0.05, 0.3, k))  # noqa: B023,E731
        first = rng.random() < p1
        # Longer thinking repairs some answers, less often on hard requests, and spoils a few.
        seq = (rng.random() >= 0.06) if first else (rng.random() < 0.55 * (1 - hard))
        tries = rng.random(4) < p1
        picked = tries[int(np.argmax(1.6 * tries + rng.standard_normal(4)))]
        outcomes = {
            "direct": Outcome(bool(first), dur(1), 0.0),
            "sequential": Outcome(bool(seq), dur(1, 3.0), 0.0),
            "parallel3": Outcome(bool(_vote(rng, p1, 3)), dur(3), 0.0),
            "parallel6": Outcome(bool(_vote(rng, p1, 6)), dur(6), 0.0),
            "search4": Outcome(bool(picked), dur(4), 0.6),
        }
        bias = -0.25 if group == "g1" else 0.0
        proxy = hard + bias + rng.normal(0, 0.12)
        if shifted:
            proxy = 0.45 - 0.5 * (hard - 0.45) + bias + rng.normal(0, 0.12)
        arrival = t
        if burst:
            minute, sec = divmod(t, 60.0)
            arrival = 60 * minute + sec / 4
        features = {"prompt_tokens": int(rng.integers(20, 800)), "hardness_proxy": float(np.clip(proxy, 0, 1)),
                    "catalog_tag": float(not first), "draft_agreement": float(p1),
                    "final_score": float(_sigmoid(2 * picked - 1 + rng.normal(0, .5)))}
        out.append(Request(i, float(arrival), group, features, outcomes, {"hardness": hard}))
    return out
