"""Ledger, equal-budget replay and loaded-service metrics (Lessons 6.5 and 6.6).

Reuses your Lab B workpath.py.
"""
from __future__ import annotations

from math import ceil, inf

from workpath import makespan, total_work


def outcome_ledger(branches: list[float], verifier_s: float, orchestration_s: float, workers: int) -> dict:
    """Work and critical path of one request on otherwise idle workers.

    Returns {"accelerator_s", "host_s", "path_s"}. Orchestration runs on the host after the
    last branch and before the verifier; it lengthens the path but is not accelerator work.
    """
    return {"accelerator_s": total_work(branches) + verifier_s, "host_s": orchestration_s,
            "path_s": makespan(branches, workers) + orchestration_s + verifier_s}


def replay(requests, assign: dict) -> dict:
    """Evaluate a policy on a request log. assign: {request_id: strategy}.

    Returns {"accuracy", "work" (mean accelerator-seconds per request),
             "groups": {group: accuracy}, "routes": {strategy: {"n", "accuracy", "work"}}}.
    """
    rows = [(r.group, assign[r.request_id], r.outcomes[assign[r.request_id]]) for r in requests]

    def summary(rs):
        return {"n": len(rs), "accuracy": sum(o.correct for _, _, o in rs) / len(rs),
                "work": sum(total_work(o.branches) + o.verifier_s for _, _, o in rs) / len(rs)}

    total = summary(rows)
    return {"accuracy": total["accuracy"], "work": total["work"],
            "groups": {g: summary([x for x in rows if x[0] == g])["accuracy"] for g in sorted({x[0] for x in rows})},
            "routes": {s: summary([x for x in rows if x[1] == s]) for s in sorted({x[1] for x in rows})}}


def uniform_mix(points: dict, budget: float) -> dict:
    """Best feature-free policy at a budget: {strategy: probability}, summing to 1.

    points: {strategy: (mean work, accuracy)}. A uniform policy may flip a coin between two
    strategies, so it can spend any amount between their costs. Maximise expected accuracy
    subject to expected work <= budget (tolerate 1e-9). One or two strategies are enough.
    Prefer less work on equal accuracy. ValueError if even the cheapest one does not fit.
    """
    best = None
    for a, (wa, qa) in points.items():
        if wa > budget + 1e-9:
            continue
        options = [(qa, -wa, {a: 1.0})]
        for b, (wb, qb) in points.items():
            if wb > budget:
                x = (budget - wa) / (wb - wa)
                options.append((qa + x * (qb - qa), -budget, {a: 1 - x, b: x}))
        for q, w, mix in options:
            if best is None or (round(q, 12), w) > best[0]:
                best = ((round(q, 12), w), mix)
    if best is None:
        raise ValueError("no strategy fits the budget")
    return best[1]


def compare(policy: dict, baseline: dict, *, budget_tol: float = 0.02, max_group_drop: float = 0.02) -> dict:
    """Compare two replay-style dicts {"accuracy", "work", "groups"}.

    gain           accuracy difference, policy - baseline
    equal_budget   |work difference| / baseline work <= budget_tol
    regressed      sorted groups whose accuracy fell by more than max_group_drop
    creditable     gain > 0, at equal budget, with no regressed group
    """
    gain = policy["accuracy"] - baseline["accuracy"]
    equal = abs(policy["work"] - baseline["work"]) / baseline["work"] <= budget_tol + 1e-12
    bad = sorted(g for g in baseline["groups"] if baseline["groups"][g] - policy["groups"][g] > max_group_drop + 1e-12)
    return {"gain": gain, "equal_budget": equal, "regressed": bad, "creditable": gain > 0 and equal and not bad}


def slo_report(records: list[dict], horizon_s: float) -> dict:
    """Service metrics from serving records (see fixtures/serving.py).

    goodput_rps    correct AND delivered requests per second of horizon
    delivered      share of requests that finished before their deadline
    accuracy_all   correct and delivered / all requests
    waste_share    executed seconds of cancelled requests / all executed seconds (0 if none)
    p95_latency_s  nearest-rank 95th percentile over ALL requests; a cancelled request has
                   infinite latency, so the result may be math.inf
    """
    n = len(records)
    done = [r for r in records if r["finish_s"] is not None]
    good = sum(r["correct"] for r in done)
    executed = sum(r["executed_s"] for r in records)
    wasted = sum(r["executed_s"] for r in records if r["finish_s"] is None)
    lat = sorted(r["finish_s"] - r["arrival_s"] if r["finish_s"] is not None else inf for r in records)
    return {"goodput_rps": good / horizon_s, "delivered": len(done) / n, "accuracy_all": good / n,
            "waste_share": wasted / executed if executed else 0.0, "p95_latency_s": lat[ceil(.95 * n) - 1]}
