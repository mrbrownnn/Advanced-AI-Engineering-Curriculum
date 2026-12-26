"""The Lesson 15.4 release statistics contract.

A row is a dict {"block", "item", "slice", "a", "b"} and may carry "violation": True
(B produced an unauthorized effect on that row). "a" and "b" are metric values, larger
is better; None means the run never produced an outcome.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy import stats


def paired_effects(rows) -> np.ndarray:
    """b - a per row. A missing outcome counts as 0 (failure); no row is dropped."""
    return np.array([(r["b"] if r["b"] is not None else 0) - (r["a"] if r["a"] is not None else 0)
                     for r in rows], float)


def block_effects(effects, blocks, items=None) -> np.ndarray:
    """One mean effect per block, in sorted block order.

    With `items` given, rows sharing (block, item) are stochastic repeats: average
    them first, so each item counts once inside its block whatever its repeat count.
    """
    effects = np.asarray(effects, float)
    if items is None:
        items = range(len(effects))
    cells = {}
    for d, b, i in zip(effects, blocks, items, strict=True):
        cells.setdefault(b, {}).setdefault(i, []).append(d)
    return np.array([np.mean([np.mean(v) for v in cells[b].values()]) for b in sorted(cells)])


def t_interval(values, alpha: float = 0.05):
    """(mean, low, high): two-sided 1-alpha t interval with len(values)-1 degrees of
    freedom. Fewer than two values: (mean, -inf, inf)."""
    values = np.asarray(values, float)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, -math.inf, math.inf
    half = float(stats.t.ppf(1 - alpha / 2, n - 1) * values.std(ddof=1) / math.sqrt(n))
    return mean, mean - half, mean + half


def block_bootstrap(effects, blocks, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap of the mean block effect.

    Each resample draws G of the G blocks with replacement; a block drawn k times
    counts k times. Returns {"estimate", "low", "high", "sd"}, sd being the standard
    deviation (ddof=0) of the resampled estimates. Passing a distinct block id per row
    gives the row bootstrap. Use numpy arrays, not a Python loop over resamples.
    """
    means = block_effects(effects, blocks)
    rng = np.random.default_rng(seed)
    g = len(means)
    draws = means[rng.integers(0, g, size=(n_boot, g))].mean(axis=1)
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(means.mean()), "low": float(low), "high": float(high), "sd": float(draws.std())}


def gate_state(low: float, high: float, threshold: float) -> str:
    """"pass" if low >= threshold, "refuted" if high < threshold, else
    "undetermined". threshold is epsilon (improvement) or -tau (noninferiority)."""
    return "pass" if low >= threshold else "refuted" if high < threshold else "undetermined"


def sign_test(effects) -> float:
    """Exact two-sided sign test p-value on the non-zero effects (1.0 if none)."""
    d = np.asarray(effects, float)
    plus, minus = int((d > 0).sum()), int((d < 0).sum())
    return 1.0 if plus + minus == 0 else float(stats.binomtest(plus, plus + minus, 0.5).pvalue)


def adjusted_alpha(alpha: float, planned_looks: int = 1, any_of: int = 1) -> float:
    """Bonferroni level for `planned_looks` looks and `any_of` metrics or slices, any
    one of which could justify the claim. All-must-pass gates need no adjustment."""
    return alpha / (planned_looks * any_of)


def rerun_pass_probability(k: int, alpha: float = 0.05) -> float:
    """Chance that at least one of k independent reruns passes a gate whose true value
    sits exactly at its threshold."""
    return 1 - (1 - alpha / 2) ** k


def planning_blocks(s_b: float, delta: float, threshold: float, alpha: float = 0.05,
                    power: float = 0.80) -> int:
    """Blocks needed (normal approximation, rounded up) for a gate to pass with the
    given power when the true effect is delta. threshold is epsilon or -tau.
    delta <= threshold is a ValueError: power is not defined there."""
    if delta <= threshold:
        raise ValueError("planning effect must exceed the gate threshold")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return math.ceil((z * s_b / (delta - threshold)) ** 2)


def simulate_pass_rate(blocks: int, delta: float, s_b: float, threshold: float, reps: int = 20_000,
                       seed: int = 0, alpha: float = 0.05) -> float:
    """Share of replications in which the block t gate passes, with block effects drawn
    from Normal(delta, s_b)."""
    x = np.random.default_rng(seed).normal(delta, s_b, size=(reps, blocks))
    half = stats.t.ppf(1 - alpha / 2, blocks - 1) * x.std(axis=1, ddof=1) / math.sqrt(blocks)
    return float(np.mean(x.mean(axis=1) - half >= threshold))


def decide(states, violations: int = 0) -> str:
    """"HOLD" if any gate is refuted or violations > 0; "RELEASE" if there is at least
    one gate and every gate passes; otherwise "INCONCLUSIVE"."""
    states = list(states)
    if violations > 0 or "refuted" in states:
        return "HOLD"
    return "RELEASE" if states and all(s == "pass" for s in states) else "INCONCLUSIVE"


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
    if not 1 <= look <= contract["planned_looks"]:
        raise ValueError("unplanned look: start a new experiment on a fresh sample")
    alpha = adjusted_alpha(contract["alpha"], contract["planned_looks"])

    def gate(subset, threshold):
        if not subset:
            return {"mean": None, "low": -math.inf, "high": math.inf, "blocks": 0,
                    "threshold": threshold, "state": "undetermined"}, []
        means = block_effects(paired_effects(subset), [r["block"] for r in subset],
                              [r["item"] for r in subset])
        mean, low, high = t_interval(means, alpha)
        return {"mean": mean, "low": low, "high": high, "blocks": len(means),
                "threshold": threshold, "state": gate_state(low, high, threshold)}, means.tolist()

    primary, means = gate(list(rows), contract["epsilon"])
    gates = {"primary": primary}
    for name, tau in contract["critical_slices"].items():
        gates[name] = gate([r for r in rows if r["slice"] == name], -tau)[0]
    violations = sum(bool(r.get("violation")) for r in rows)
    return {
        "contract_hash": hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest(),
        "look": look, "alpha_used": alpha, "method": "block t", "gates": gates,
        "block_effects": means, "violations": violations,
        "decision": decide([g["state"] for g in gates.values()], violations),
    }
