"""Flip tables, noninferiority gates, the release decision and planning size."""
from __future__ import annotations

import math

from scipy.stats import norm

from blocks import block_effects, mean_interval


def flip_table(rows: list[dict]) -> dict:
    """Item-level 2x2 counts {"a","b","c","d"}.

    With repeated samples, an item passes under an arm when MORE THAN HALF of its
    repeats pass (a tie counts as fail).
    """
    votes: dict = {}
    for r in rows:
        votes.setdefault(r["item_id"], {"old": [], "new": []})[r["arm"]].append(r["passed"])
    table = dict.fromkeys("abcd", 0)
    for v in votes.values():
        old, new = (2 * sum(v[a]) > len(v[a]) for a in ("old", "new"))
        table["a" if old and new else "b" if old else "c" if new else "d"] += 1
    return table


def table_stats(a: int, b: int, c: int, d: int) -> dict:
    """{"n","delta","r_reg","sd","se"} from a 2x2 table, using the Lesson 17.2 formulas."""
    n = a + b + c + d
    delta = (c - b) / n
    sd = math.sqrt((b + c - n * delta ** 2) / (n - 1))
    return {"n": n, "delta": delta, "r_reg": b / n, "sd": sd, "se": sd / math.sqrt(n)}


def gate_state(lower: float, upper: float, tau: float) -> str:
    """"pass" if lower >= -tau, "refuted" if upper < -tau, else "undetermined"."""
    if lower >= -tau:
        return "pass"
    if upper < -tau:
        return "refuted"
    return "undetermined"


def decide(states: list[str]) -> str:
    """"HOLD" if any gate is refuted; "RELEASE" only if every gate passes;
    otherwise "INCONCLUSIVE". No gates at all is "INCONCLUSIVE".
    """
    if "refuted" in states:
        return "HOLD"
    if states and all(s == "pass" for s in states):
        return "RELEASE"
    return "INCONCLUSIVE"


def release_report(rows: list[dict], contract: dict) -> dict:
    """Apply a predeclared contract.

    contract = {"block": field, "tau_global": float,
                "tau_slices": {slice_name: float}, "confidence": float}
    Returns {"gates": {name: {"n_blocks","mean","lower","upper","state","flips"}},
             "decision": str}. Gate names are "global" (all rows) and each declared
    slice. A declared slice with fewer than two blocks is "undetermined" with
    mean/lower/upper None: a gate that cannot be evaluated has not passed.
    """
    gates = {}
    wanted = [("global", rows, contract["tau_global"])]
    for name, tau in contract["tau_slices"].items():
        wanted.append((name, [r for r in rows if r["slice"] == name], tau))
    for name, sub, tau in wanted:
        effects = block_effects(sub, contract["block"])
        if len(effects) < 2:
            mean = lower = upper = None
            state = "undetermined"
        else:
            mean, lower, upper = mean_interval(effects, contract["confidence"])
            state = gate_state(lower, upper, tau)
        gates[name] = {"n_blocks": len(effects), "mean": mean, "lower": lower, "upper": upper,
                       "state": state, "flips": flip_table(sub)}
    return {"gates": gates, "decision": decide([g["state"] for g in gates.values()])}


def required_blocks(delta: float, sd: float, tau: float, alpha: float = 0.05,
                    power: float = 0.80) -> int:
    """Independent blocks needed for the lower bound to clear -tau with probability
    `power` when the true effect is `delta`. Rounds up. Raises ValueError when
    delta <= -tau (no sample size can do it).
    """
    if delta + tau <= 0:
        raise ValueError("true effect is at or beyond the margin")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return math.ceil((z * sd / (delta + tau)) ** 2)
