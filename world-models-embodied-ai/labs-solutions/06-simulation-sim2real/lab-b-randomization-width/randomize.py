"""Randomization ranges and training under them (Lesson WM6.3)."""
from __future__ import annotations

import numpy as np

INTEGER = ("latency",)          # parameters that take whole numbers only


def sample(ranges: dict, n: int, rng) -> dict:
    """Draw n parameter vectors xi. ranges maps name -> (low, high). Returns name -> array [n].

    Each parameter is uniform on [low, high] and independent of the others. Names in
    INTEGER take whole numbers, and both ends can occur. low == high gives a constant.
    """
    out = {}
    for name, (low, high) in ranges.items():
        if name in INTEGER:
            out[name] = rng.integers(low, high + 1, size=n)
        else:
            out[name] = rng.uniform(low, high, size=n)
    return out


def uncovered(ranges: dict, config: dict) -> list[str]:
    """Names (sorted) whose value in config lies outside the trained range. Ends count as inside."""
    return sorted(k for k, (low, high) in ranges.items() if not low <= config[k] <= high)


def expected_success(trained: tuple, reality: tuple, inside: float, outside: float) -> float:
    """Expected success when the real value is uniform on `reality` (low < high).

    The policy succeeds with rate `inside` where reality falls in the interval `trained`
    and with rate `outside` elsewhere. The two intervals may overlap only partly or not at all.
    """
    overlap = max(0.0, min(trained[1], reality[1]) - max(trained[0], reality[0]))
    share = overlap / (reality[1] - reality[0])
    return share * inside + (1 - share) * outside


def train(ranges: dict, rollout, seed: int, *, mean, std, generations=20, population=40, episodes=32, elite=8,
          floor=0.02):
    """Cross-entropy search for the domain-randomization objective. Returns the final mean [D].

    Each generation:
      1. draw `population` candidates from a normal with the current mean and std (one std per gain);
      2. draw `episodes` new parameter vectors with sample(ranges, ...);
      3. call rollout(candidates, params, seed_for_this_generation)["ret"], an array [population, episodes];
      4. score each candidate by the objective of Lesson WM6.3;
      5. set mean and std from the `elite` best candidates, and add `floor` to std.
    All candidates of a generation meet the same episodes; a new generation gets new ones.
    All randomness comes from `seed`.
    """
    rng = np.random.default_rng(seed)
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    for _ in range(generations):
        candidates = rng.normal(mean, std, (population, len(mean)))
        params = sample(ranges, episodes, rng)
        score = rollout(candidates, params, int(rng.integers(2**31)))["ret"].mean(axis=1)
        best = candidates[np.argsort(-score)[:elite]]
        mean, std = best.mean(axis=0), best.std(axis=0) + floor
    return mean
