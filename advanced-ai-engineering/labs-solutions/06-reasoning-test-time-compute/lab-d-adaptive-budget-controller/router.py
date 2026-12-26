"""Feature audit, value table and budgeted route choice (Lesson 6.6)."""
from __future__ import annotations

from bisect import bisect_right
from itertools import product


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
    out = {}
    for f in features:
        problems, seen, stack = set(), set(), list(f["derived_from"])
        if f["available_ms"] > decision_ms:
            problems.add("late")
        while stack:
            s = stack.pop()
            if s in seen:
                continue
            seen.add(s)
            if s in forbidden_roots:
                problems.add("leak")
            elif s in lineage:
                stack.extend(lineage[s])
            elif s not in allowed_roots:
                problems.add("unknown")
        out[f["name"]] = sorted(problems)
    return out


def bin_of(value: float, edges: list[float]) -> int:
    """Bin index for sorted inner edges. A value equal to an edge belongs to the upper bin."""
    return bisect_right(edges, value)


def fit_table(train, feature: str, edges: list[float]) -> tuple[dict, dict]:
    """Estimate value and cost per bin on TRAINING requests only.

    Returns (table, shares):
      table[bin][strategy] = {"acc": mean correctness, "work": mean accelerator-seconds}
      shares[bin] = fraction of training requests in the bin
    Work of an outcome = all branches plus the verifier pass. Bins with no request are left out.
    """
    groups: dict[int, list] = {}
    for r in train:
        groups.setdefault(bin_of(r.features[feature], edges), []).append(r)
    table = {}
    for b, rs in groups.items():
        table[b] = {}
        for s in rs[0].outcomes:
            os = [r.outcomes[s] for r in rs]
            table[b][s] = {"acc": sum(o.correct for o in os) / len(os),
                           "work": sum(sum(o.branches) + o.verifier_s for o in os) / len(os)}
    return table, {b: len(rs) / len(train) for b, rs in groups.items()}


def choose_routes(table: dict, shares: dict, budget: float) -> dict:
    """{bin: strategy} with the highest expected accuracy whose expected work fits the budget.

    expected accuracy = sum over bins of share * acc; expected work = sum of share * work.
    The budget is an AVERAGE per request: a cheap bin may pay for an expensive one. Spending
    exactly the budget is allowed (tolerate 1e-9). On equal accuracy prefer less work.
    Bins may offer different strategies. ValueError if nothing fits. Bins and strategies are
    few, so trying every combination is fine.
    """
    bins, best = sorted(table), None
    for combo in product(*(table[b] for b in bins)):
        work = sum(shares[b] * table[b][s]["work"] for b, s in zip(bins, combo))
        acc = sum(shares[b] * table[b][s]["acc"] for b, s in zip(bins, combo))
        if work <= budget + 1e-9:
            key = (round(acc, 12), -work)
            if best is None or key > best[0]:
                best = (key, dict(zip(bins, combo)))
    if best is None:
        raise ValueError("no route fits the budget")
    return best[1]
