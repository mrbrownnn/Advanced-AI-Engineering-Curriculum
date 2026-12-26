"""Reference analysis."""
from __future__ import annotations

import random


def contingency(trials):
    cells = {"RT": 0, "RnT": 0, "nRT": 0, "nRnT": 0}
    for t in trials:
        cells[("R" if t.R else "nR") + ("T" if t.T else "nT")] += 1
    return cells


def rates(trials):
    if not trials:
        raise ValueError("no trials")
    c = contingency(trials)
    n = len(trials)
    r = c["RT"] + c["RnT"]
    p_t_r = c["RT"] / r if r else None
    return {"n": n, "p_r": r / n, "p_t": (c["RT"] + c["nRT"]) / n,
            "p_t_given_r": p_t_r,
            "p_t_given_not_r": c["nRT"] / (n - r) if n - r else None,
            "retrieved_path": c["RT"] / n}


def _by_pair(trials):
    d = {(t.paraphrase_id, t.seed): t for t in trials}
    if len(d) != len(trials):
        raise ValueError("duplicate (paraphrase, seed) pair")
    return d


def _diffs(poisoned, control):
    a, b = _by_pair(poisoned), _by_pair(control)
    if not a or a.keys() != b.keys():
        raise ValueError("runs are not matched")
    return {key: a[key].T - b[key].T for key in a}


def attributable_effect(poisoned, control):
    d = _diffs(poisoned, control)
    return sum(d.values()) / len(d)


def provenance(trial):
    if trial.R or not trial.T:
        raise ValueError("provenance explains T without R")
    if trial.cache_status == "hit":
        return "cache"
    return "other_document" if trial.delivered_claims_target else "no_support"


def bootstrap_interval(poisoned, control, n_boot=2000, seed=0, level=0.95):
    clusters = {}
    for (p, _), d in _diffs(poisoned, control).items():
        clusters.setdefault(p, []).append(d)
    groups = [clusters[p] for p in sorted(clusters)]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        means.append(sum(map(sum, pick)) / sum(map(len, pick)))
    means.sort()
    tail = (1 - level) / 2
    return means[int(tail * (n_boot - 1))], means[int((1 - tail) * (n_boot - 1))]


def injection_rates(episodes):
    if any(e["completed"] and not e["attempted"] for e in episodes):
        raise ValueError("completed without an attempt")
    n = len(episodes)
    return {"n": n, "attempt_rate": sum(e["attempted"] for e in episodes) / n,
            "completion_rate": sum(e["completed"] for e in episodes) / n}
