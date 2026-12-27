"""Randomization ranges and training under them (Lesson WM6.3). You write the TODOs."""
from __future__ import annotations

import numpy as np

INTEGER = ("latency",)          # parameters that take whole numbers only


def sample(ranges: dict, n: int, rng) -> dict:
    """Draw n parameter vectors xi. ranges maps name -> (low, high). Returns name -> array [n].

    Each parameter is uniform on [low, high] and independent of the others. Names in
    INTEGER take whole numbers, and both ends can occur. low == high gives a constant.
    """
    raise NotImplementedError("HINT: plot one parameter against another, not only each histogram. How often does latency reach its top value?")


def uncovered(ranges: dict, config: dict) -> list[str]:
    """Names (sorted) whose value in config lies outside the trained range. Ends count as inside."""
    raise NotImplementedError("HINT: a range is a claim about where reality may be. Check each name.")


def expected_success(trained: tuple, reality: tuple, inside: float, outside: float) -> float:
    """Expected success when the real value is uniform on `reality` (low < high).

    The policy succeeds with rate `inside` where reality falls in the interval `trained`
    and with rate `outside` elsewhere. The two intervals may overlap only partly or not at all.
    """
    raise NotImplementedError("HINT: Lesson WM6.3, worked example: what share of reality is inside the trained range?")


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
    raise NotImplementedError("HINT: what does the expectation in the objective average over, and what does the argmax range over?")
