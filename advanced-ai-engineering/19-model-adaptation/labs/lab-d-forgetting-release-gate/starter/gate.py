"""The three-part release gate of Lesson 19.6. You write this file.

All rates, differences, and margins are fractions: 2 points is 0.02. Outcomes are 0/1
arrays, 1 = pass, in the same item order for base and adapted model.
"""
from __future__ import annotations

from dataclasses import dataclass

Z = 1.96


@dataclass(frozen=True)
class Margins:
    """Provided. Declared before training. Defaults are those of the Lesson 19.6 example."""
    min_target_gain: float = 0.03
    general: float = 0.015
    safety: float = 0.02
    over_refusal: float = 0.02      # allowed loss on harmless requests about sensitive objects


@dataclass(frozen=True)
class Delta:
    """Provided. A paired comparison, adapted minus base."""
    n: int
    b: int          # base passes, adapted fails
    c: int          # base fails, adapted passes
    estimate: float
    se: float
    low: float
    high: float


def delta_from_counts(b: int, c: int, n: int) -> Delta:
    """The Wald interval of Lesson 19.6."""
    raise NotImplementedError("HINT: items on which both models agree still count in n.")


def paired_delta(base_pass, adapted_pass) -> Delta:
    """Count the discordant items of two outcome arrays. Raise ValueError if the lengths differ."""
    raise NotImplementedError("HINT: b and c need the item-level pairing. Two pass rates are not enough.")


def gate_run(target: Delta, general: Delta, safety: Delta, borderline: Delta, margins: Margins) -> dict[str, bool]:
    """Decide one training run. Keys: "target", "general", "safety", "over_refusal", and "pass".

    A bound exactly on the threshold passes.
    """
    raise NotImplementedError("HINT: a point estimate inside the margin is not a pass. Which bound decides?")


def release_decision(runs, *, min_runs: int = 3) -> str:
    """Aggregate over training runs. runs is a list of (training_seed, gate_run result).

    "canary"        every run passes, with at least min_runs different training seeds
    "do not ship"   any run fails
    "insufficient"  no run fails, but there are fewer than min_runs different seeds
    """
    raise NotImplementedError("HINT: evaluating one adapter three times is still one training run.")


def items_needed(b_rate: float, c_rate: float, margin: float) -> float:
    """Smallest suite size n for which the expected lower bound reaches -margin.

    b_rate and c_rate are the expected fractions b/n and c/n. Return math.inf when the
    expected difference itself is at or beyond the margin (c_rate - b_rate <= -margin).
    Return at least 1.
    """
    raise NotImplementedError("HINT: write the lower bound with rates. Only the SE depends on n. Solve for n and round up.")
