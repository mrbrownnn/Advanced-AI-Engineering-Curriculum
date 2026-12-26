"""A small prompt optimizer with a complete ledger (Lessons 17.3-17.4)."""
from __future__ import annotations


def score(outcomes: list, failure_score: float = 0.0) -> float:
    """Mean outcome. A None (failed execution) counts as failure_score; it is not
    dropped. Empty input raises ValueError.
    """
    if not outcomes:
        raise ValueError("nothing to score")
    return sum(failure_score if o is None else o for o in outcomes) / len(outcomes)


def call_ledger(trials: int, minibatch: int, full_every: int, val_items: int,
                calls_per_example: int) -> dict:
    """Task-model calls for the Lesson 17.3 schedule: minibatch trials, a full
    evaluation after every `full_every` trials, and one initial full evaluation of
    the default program. Proposal-model calls are not included.

    Returns {"minibatch_evals","full_evals","program_evals","lm_calls"}, where the
    *_evals entries count program-example evaluations except full_evals, which
    counts full evaluations.
    """
    mini = trials * minibatch
    full = trials // full_every + 1
    program = mini + full * val_items
    return {"minibatch_evals": mini, "full_evals": full, "program_evals": program,
            "lm_calls": program * calls_per_example}


def run_search(world, val_ids, n_candidates: int, rng, metric: str = "valid",
               adaptive: bool = True, calls_per_example: int = 1) -> dict:
    """Propose n_candidates, score each on val_ids, keep the best.

    adaptive=True proposes each candidate from the best so far (the carried-over
    prompt until something beats it); False always proposes from the carried-over
    prompt. The winner is the highest validation score among PROPOSED candidates
    (first one on a tie).

    Returns {"best": Candidate, "best_score": float,
             "history": [{"id","parent","score","errors"}] one per candidate,
             "lm_calls": int}. lm_calls counts every item sent to the model,
    including the one evaluation of the carried-over prompt.
    """
    val_ids = list(val_ids)
    calls = 0

    def measure(cand):
        nonlocal calls
        out = world.evaluate(cand, val_ids, metric=metric)
        calls += len(out) * calls_per_example
        return score(out), sum(o is None for o in out)

    incumbent_score, _ = measure(world.carried)
    incumbent = world.carried
    best, best_score, history = None, float("-inf"), []
    for _ in range(n_candidates):
        cand = world.propose(incumbent if adaptive else world.carried, rng)
        s, errors = measure(cand)
        history.append({"id": cand.id, "parent": cand.parent, "score": s, "errors": errors})
        if s > best_score:
            best, best_score = cand, s
        if s > incumbent_score:
            incumbent, incumbent_score = cand, s
    return {"best": best, "best_score": best_score, "history": history, "lm_calls": calls}
