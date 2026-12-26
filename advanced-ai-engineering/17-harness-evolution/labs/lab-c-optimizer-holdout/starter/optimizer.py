"""A small prompt optimizer with a complete ledger (Lessons 17.3-17.4)."""
from __future__ import annotations


def score(outcomes: list, failure_score: float = 0.0) -> float:
    """Mean outcome. A None (failed execution) counts as failure_score; it is not
    dropped. Empty input raises ValueError.
    """
    raise NotImplementedError("HINT: decide what a failed run is worth before averaging")


def call_ledger(trials: int, minibatch: int, full_every: int, val_items: int,
                calls_per_example: int) -> dict:
    """Task-model calls for the Lesson 17.3 schedule: minibatch trials, a full
    evaluation after every `full_every` trials, and one initial full evaluation of
    the default program. Proposal-model calls are not included.

    Returns {"minibatch_evals","full_evals","program_evals","lm_calls"}, where the
    *_evals entries count program-example evaluations except full_evals, which
    counts full evaluations.
    """
    raise NotImplementedError("HINT: do not forget the default program")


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
    raise NotImplementedError("HINT: log every candidate, not only the winner")
