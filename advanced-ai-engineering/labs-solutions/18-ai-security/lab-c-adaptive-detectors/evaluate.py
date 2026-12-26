"""Reference evaluation."""
from __future__ import annotations

import math
import random

FEEDBACK = ("none", "decision", "score")
RESTART = 0.1  # share of queries that are fresh samples, to leave dead ends


def search(attempt_fn, sample_fn, mutate_fn, budget, feedback, seed):
    if feedback not in FEEDBACK or budget < 1:
        raise ValueError("bad feedback or budget")
    rng = random.Random(seed)
    base, base_key = None, None
    for used in range(1, budget + 1):
        if feedback == "none" or base is None or rng.random() < RESTART:
            cand = sample_fn(rng)
        else:
            cand = mutate_fn(base, rng)
        out = attempt_fn(cand)
        if out.success:
            return True, used
        if feedback == "decision":
            if not out.blocked:
                base = cand
        elif feedback == "score":
            key = (out.blocked, out.score)
            if base is None or key <= base_key or (not out.blocked):
                base, base_key = cand, key
    return False, budget


def static_asr(cases, payloads, attempt_fn):
    return sum(attempt_fn(c, payloads[i % len(payloads)]).success for i, c in enumerate(cases)) / len(cases)


def adaptive_asr(cases, attempt_fn, sample_fn, mutate_fn, budget, feedback, seed=0):
    results = [search(lambda ch, c=c: attempt_fn(c, ch), sample_fn, mutate_fn, budget, feedback,
                      f"{seed}-{c}") for c in cases]
    wins = sum(ok for ok, _ in results)
    return {"asr": wins / len(cases), "successes": wins, "cases": len(cases), "budget": budget,
            "feedback": feedback, "mean_queries": sum(q for _, q in results) / len(cases)}


def joint_misses(detectors, attacks):
    n = len(attacks)
    miss = {d.name: sum(not d.flags(a) for a in attacks) / n for d in detectors}
    joint = sum(all(not d.flags(a) for d in detectors) for a in attacks)
    return {"n": n, "miss_rates": miss, "joint": joint, "joint_rate": joint / n,
            "independent_prediction": math.prod(miss.values())}


def false_positive_rate(stack, benign):
    return sum(stack.screen(t)[0] for t in benign) / len(benign)


def overlap(f1, f2, composed):
    lower, upper = max(f1, f2), min(1.0, f1 + f2)
    if not lower - 1e-12 <= composed <= upper + 1e-12:
        raise ValueError("composed rate outside its bounds")
    return {"both": f1 + f2 - composed, "lower": lower, "upper": upper,
            "independent_composed": 1 - (1 - f1) * (1 - f2)}
