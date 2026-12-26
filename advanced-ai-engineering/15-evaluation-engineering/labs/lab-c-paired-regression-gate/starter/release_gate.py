"""The Lesson 15.4 release statistics contract.

A row is a dict {"block", "item", "slice", "a", "b"} and may carry "violation": True
(B produced an unauthorized effect on that row). "a" and "b" are metric values, larger
is better; None means the run never produced an outcome.
"""
from __future__ import annotations

import math

import numpy as np


def paired_effects(rows) -> np.ndarray:
    """b - a per row. A missing outcome counts as 0 (failure); no row is dropped."""
    raise NotImplementedError("HINT: which rows would success-only scoring delete?")


def block_effects(effects, blocks, items=None) -> np.ndarray:
    """One mean effect per block, in sorted block order.

    With `items` given, rows sharing (block, item) are stochastic repeats: average
    them first, so each item counts once inside its block whatever its repeat count.
    """
    raise NotImplementedError("HINT: repeats inside an item first, then items inside a block.")


def t_interval(values, alpha: float = 0.05):
    """(mean, low, high): two-sided 1-alpha t interval with len(values)-1 degrees of
    freedom. Fewer than two values: (mean, -inf, inf)."""
    raise NotImplementedError("HINT: the degrees of freedom come from the number of values you pass.")


def block_bootstrap(effects, blocks, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap of the mean block effect.

    Each resample draws G of the G blocks with replacement; a block drawn k times
    counts k times. Returns {"estimate", "low", "high", "sd"}, sd being the standard
    deviation (ddof=0) of the resampled estimates. Passing a distinct block id per row
    gives the row bootstrap. Use numpy arrays, not a Python loop over resamples.
    """
    raise NotImplementedError("HINT: resample the independent unit; keep multiplicity.")


def gate_state(low: float, high: float, threshold: float) -> str:
    """"pass" if low >= threshold, "refuted" if high < threshold, else
    "undetermined". threshold is epsilon (improvement) or -tau (noninferiority)."""
    raise NotImplementedError("HINT: Lesson 15.4 item 3: three states, not two.")


def sign_test(effects) -> float:
    """Exact two-sided sign test p-value on the non-zero effects (1.0 if none)."""
    raise NotImplementedError("HINT: ties carry no direction.")


def adjusted_alpha(alpha: float, planned_looks: int = 1, any_of: int = 1) -> float:
    """Bonferroni level for `planned_looks` looks and `any_of` metrics or slices, any
    one of which could justify the claim. All-must-pass gates need no adjustment."""
    raise NotImplementedError("HINT: Lesson 15.4 item 5.")


def rerun_pass_probability(k: int, alpha: float = 0.05) -> float:
    """Chance that at least one of k independent reruns passes a gate whose true value
    sits exactly at its threshold."""
    raise NotImplementedError("HINT: what is the chance that every rerun fails?")


def planning_blocks(s_b: float, delta: float, threshold: float, alpha: float = 0.05,
                    power: float = 0.80) -> int:
    """Blocks needed (normal approximation, rounded up) for a gate to pass with the
    given power when the true effect is delta. threshold is epsilon or -tau.
    delta <= threshold is a ValueError: power is not defined there."""
    raise NotImplementedError("HINT: Lesson 15.4 item 7.")


def simulate_pass_rate(blocks: int, delta: float, s_b: float, threshold: float, reps: int = 20_000,
                       seed: int = 0, alpha: float = 0.05) -> float:
    """Share of replications in which the block t gate passes, with block effects drawn
    from Normal(delta, s_b)."""
    raise NotImplementedError("HINT: draw many samples of G block effects and apply the gate to each.")


def decide(states, violations: int = 0) -> str:
    """"HOLD" if any gate is refuted or violations > 0; "RELEASE" if there is at least
    one gate and every gate passes; otherwise "INCONCLUSIVE"."""
    raise NotImplementedError("HINT: which of the three decisions needs every gate?")


def run_gate(rows, contract: dict, look: int = 1) -> dict:
    """Evaluate a predeclared contract and return the Release Decision Record.

    contract: {"epsilon", "critical_slices": {slice: tau}, "alpha", "planned_looks"}.
    Primary gate (improvement, threshold epsilon): block t interval over all rows.
    One noninferiority gate (threshold -tau) per critical slice, from that slice's
    rows only and only the blocks that have them. Repeats are averaged per item.
    Every gate uses adjusted_alpha(alpha, planned_looks). look outside
    1..planned_looks is a ValueError (an unplanned look is a new experiment).
    A critical slice with no rows is "undetermined" (blocks 0, mean None).

    Returns {"contract_hash", "look", "alpha_used", "method": "block t",
             "gates": {name: {"mean","low","high","blocks","threshold","state"}},
             "block_effects": list for the primary gate, "violations": int,
             "decision"}; the primary gate is named "primary".
    """
    raise NotImplementedError("HINT: build one gate function and reuse it for the primary and each critical slice.")
