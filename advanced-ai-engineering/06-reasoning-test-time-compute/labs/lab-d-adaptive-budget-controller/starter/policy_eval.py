"""Ledger, equal-budget replay and loaded-service metrics (Lessons 6.5 and 6.6).

Reuses your Lab B workpath.py.
"""
from __future__ import annotations


def outcome_ledger(branches: list[float], verifier_s: float, orchestration_s: float, workers: int) -> dict:
    """Work and critical path of one request on otherwise idle workers.

    Returns {"accelerator_s", "host_s", "path_s"}. Orchestration runs on the host after the
    last branch and before the verifier; it lengthens the path but is not accelerator work.
    """
    raise NotImplementedError("HINT: Which parts add up, and which parts wait for each other?")


def replay(requests, assign: dict) -> dict:
    """Evaluate a policy on a request log. assign: {request_id: strategy}.

    Returns {"accuracy", "work" (mean accelerator-seconds per request),
             "groups": {group: accuracy}, "routes": {strategy: {"n", "accuracy", "work"}}}.
    """
    raise NotImplementedError("HINT: Look up the outcome of the assigned strategy for each request, then summarise three times.")


def uniform_mix(points: dict, budget: float) -> dict:
    """Best feature-free policy at a budget: {strategy: probability}, summing to 1.

    points: {strategy: (mean work, accuracy)}. A uniform policy may flip a coin between two
    strategies, so it can spend any amount between their costs. Maximise expected accuracy
    subject to expected work <= budget (tolerate 1e-9). One or two strategies are enough.
    Prefer less work on equal accuracy. ValueError if even the cheapest one does not fit.
    """
    raise NotImplementedError("HINT: For a cheap and an expensive strategy, which mixing probability spends exactly the budget?")


def compare(policy: dict, baseline: dict, *, budget_tol: float = 0.02, max_group_drop: float = 0.02) -> dict:
    """Compare two replay-style dicts {"accuracy", "work", "groups"}.

    gain           accuracy difference, policy - baseline
    equal_budget   |work difference| / baseline work <= budget_tol
    regressed      sorted groups whose accuracy fell by more than max_group_drop
    creditable     gain > 0, at equal budget, with no regressed group
    """
    raise NotImplementedError("HINT: Check the spend and the groups before you celebrate the gain.")


def slo_report(records: list[dict], horizon_s: float) -> dict:
    """Service metrics from serving records (see fixtures/serving.py).

    goodput_rps    correct AND delivered requests per second of horizon
    delivered      share of requests that finished before their deadline
    accuracy_all   correct and delivered / all requests
    waste_share    executed seconds of cancelled requests / all executed seconds (0 if none)
    p95_latency_s  nearest-rank 95th percentile over ALL requests; a cancelled request has
                   infinite latency, so the result may be math.inf
    """
    raise NotImplementedError("HINT: Decide first what a cancelled request contributes to each metric.")
