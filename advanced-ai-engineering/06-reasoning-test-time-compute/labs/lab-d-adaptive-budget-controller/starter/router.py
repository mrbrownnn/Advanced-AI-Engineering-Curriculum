"""Feature audit, value table and budgeted route choice (Lesson 6.6)."""
from __future__ import annotations


def audit_features(features: list[dict], lineage: dict, *, decision_ms: float,
                   allowed_roots: frozenset, forbidden_roots: frozenset) -> dict[str, list[str]]:
    """{feature name: sorted list of problems}. An empty list means the router may use it.

    features: {"name", "available_ms", "derived_from": [source, ...]}.
    lineage: {source: [the sources it was built from]}. A source missing from lineage is a root.
    Problems:
      "late"     available_ms is after decision_ms (exactly at decision_ms is in time)
      "leak"     some ancestor, at any distance, is a forbidden root
      "unknown"  some ancestor is a root in neither set; treat it as unusable until explained
    Lineage may contain cycles; the audit must still end.
    """
    raise NotImplementedError("HINT: Walk the lineage back to its roots and remember what you have visited.")


def bin_of(value: float, edges: list[float]) -> int:
    """Bin index for sorted inner edges. A value equal to an edge belongs to the upper bin."""
    raise NotImplementedError("HINT: See the bisect module.")


def fit_table(train, feature: str, edges: list[float]) -> tuple[dict, dict]:
    """Estimate value and cost per bin on TRAINING requests only.

    Returns (table, shares):
      table[bin][strategy] = {"acc": mean correctness, "work": mean accelerator-seconds}
      shares[bin] = fraction of training requests in the bin
    Work of an outcome = all branches plus the verifier pass. Bins with no request are left out.
    """
    raise NotImplementedError("HINT: Group the training requests by bin, then average each strategy's correctness and work.")


def choose_routes(table: dict, shares: dict, budget: float) -> dict:
    """{bin: strategy} with the highest expected accuracy whose expected work fits the budget.

    expected accuracy = sum over bins of share * acc; expected work = sum of share * work.
    The budget is an AVERAGE per request: a cheap bin may pay for an expensive one. Spending
    exactly the budget is allowed (tolerate 1e-9). On equal accuracy prefer less work.
    Bins may offer different strategies. ValueError if nothing fits. Bins and strategies are
    few, so trying every combination is fine.
    """
    raise NotImplementedError("HINT: Score every combination of one strategy per bin.")
