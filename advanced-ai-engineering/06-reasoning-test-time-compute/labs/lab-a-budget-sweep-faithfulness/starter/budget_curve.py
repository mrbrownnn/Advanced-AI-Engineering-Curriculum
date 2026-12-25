"""Budget sweep analysis: quality, cost, utility, transitions, and a paired verdict (Lesson 6.5)."""
from __future__ import annotations


def budget_curve(rows: list[dict], lam: float) -> list[dict]:
    """One dict per budget, sorted by budget.

    rows: one dict per (item, budget): {"budget", "correct" (bool), "parsed" (bool), "cost"}.
    An unparsed answer is a wrong answer, not a missing row.
    Output keys: budget, n, q (accuracy over ALL rows), cost (mean executed cost per item),
    utility = q - lam * cost, invalid_rate, marginal = delta q / delta cost against the
    previous budget (None for the first budget, and None when the cost did not change).
    lam: accuracy given up per unit of cost.
    """
    raise NotImplementedError("HINT: Group by budget. Which rows belong in the denominator of Q? Which cost was really executed?")


def best_budget(curve: list[dict], key: str = "utility") -> float:
    """Budget with the largest curve[key]. On an exact tie, take the smaller budget."""
    raise NotImplementedError("HINT: Largest value first, then the smaller budget.")


def transitions(before: dict, after: dict) -> dict:
    """Per-item correctness changes between two budgets.

    before, after: {item_id: bool}. The items must be the same, else ValueError.
    Returns counts {"gained", "lost", "stayed_right", "stayed_wrong"}.
    """
    raise NotImplementedError("HINT: Compare the two budgets item by item, not the two means.")


def paired_diff_ci(before: dict, after: dict, *, seed: int, n_boot: int = 2000,
                   level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of after - before, with a percentile bootstrap over items.

    before, after: {item_id: per-item utility}. The item is the resampling unit, and its
    two values stay together. Same items required, else ValueError. Deterministic in seed.
    """
    raise NotImplementedError("HINT: Reduce each item to one difference, then resample items.")


def interval_verdict(low: float, high: float, min_effect: float) -> str:
    """Verdict on one pre-registered budget step, from the CI of its utility change.

    "loses" if the whole interval is below -min_effect, "gains" if the whole interval is
    above +min_effect, otherwise "inconclusive". min_effect >= 0.
    """
    raise NotImplementedError("HINT: The whole interval must clear the minimum effect.")
