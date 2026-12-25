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
    raise NotImplementedError("HINT: decide pass/fail per item per arm before counting flips")


def table_stats(a: int, b: int, c: int, d: int) -> dict:
    """{"n","delta","r_reg","sd","se"} from a 2x2 table, using the Lesson 17.2 formulas."""
    raise NotImplementedError("HINT: Lesson 17.2, from the 2x2 table to the standard error")


def gate_state(lower: float, upper: float, tau: float) -> str:
    """"pass" if lower >= -tau, "refuted" if upper < -tau, else "undetermined"."""
    raise NotImplementedError("HINT: compare each bound with minus tau")


def decide(states: list[str]) -> str:
    """"HOLD" if any gate is refuted; "RELEASE" only if every gate passes;
    otherwise "INCONCLUSIVE". No gates at all is "INCONCLUSIVE".
    """
    raise NotImplementedError("HINT: a gate that has not passed is not a pass")


def release_report(rows: list[dict], contract: dict) -> dict:
    """Apply a predeclared contract.

    contract = {"block": field, "tau_global": float,
                "tau_slices": {slice_name: float}, "confidence": float}
    Returns {"gates": {name: {"n_blocks","mean","lower","upper","state","flips"}},
             "decision": str}. Gate names are "global" (all rows) and each declared
    slice. A declared slice with fewer than two blocks is "undetermined" with
    mean/lower/upper None: a gate that cannot be evaluated has not passed.
    """
    raise NotImplementedError("HINT: one interval and one state per declared gate, on whole blocks")


def required_blocks(delta: float, sd: float, tau: float, alpha: float = 0.05,
                    power: float = 0.80) -> int:
    """Independent blocks needed for the lower bound to clear -tau with probability
    `power` when the true effect is `delta`. Rounds up. Raises ValueError when
    delta <= -tau (no sample size can do it).
    """
    raise NotImplementedError("HINT: the distance from the true effect to the margin must cover two z values")
