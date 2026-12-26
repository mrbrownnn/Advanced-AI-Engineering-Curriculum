"""Domain check, constructive generator and support report. You write these.

Domain (Lesson 16.2, plus cancel):
    every transfer's account was opened earlier in the trace;
    intent ids are unique; amount is 1..100;
    exactly two faults, each in payments.DOMAIN_FAULTS; cancel_after is 0 or 1.
"""
from __future__ import annotations

# Cells a good generator should reach. "attemptN:fault" means attempt N was
# actually SENT with that fault, not merely written in the trace.
BOUNDARY_CELLS = frozenset({
    "amount:1", "amount:100",
    "attempt1:req_lost", "attempt1:ack_lost", "attempt2:req_lost", "attempt2:ack_lost",
    "cancel",                 # a cancel event happened
    "two_intents_one_account",
})


def in_domain(trace) -> bool:
    """True when the trace satisfies every domain rule above. Do not execute it."""
    raise NotImplementedError("HINT: walk the steps once, remembering opened accounts and used intent ids")


def gen_constructive(rng, max_steps: int = 8):
    """One in-domain trace of 1..max_steps steps, drawn with numpy Generator rng.

    Never draws and rejects. Uses only rng for randomness. Should reach the
    BOUNDARY_CELLS often: uniform amounts rarely hit the ends.
    """
    raise NotImplementedError("HINT: choose each step from what is legal NOW; bias rare values on purpose")


def cells(trace) -> set[str]:
    """The BOUNDARY_CELLS that executing this in-domain trace reaches."""
    raise NotImplementedError("HINT: run it with payments.run and read the events")


def support_report(draws) -> dict:
    """Summarise a list of raw draws (some may be out of domain).

    Returns keys:
        draws           len(draws)
        rejection_rate  share of draws outside the domain
        boundary_hits   {cell: number of valid draws reaching it}, all cells present
        boundary_reach  share of BOUNDARY_CELLS with at least one hit
        transitions     number of distinct (kind, next kind) pairs in valid draws
        failure_yield   valid failing draws / all draws
        signatures      sorted list of distinct first signatures among valid draws
    """
    raise NotImplementedError("HINT: rejected draws stay in the denominator of the cost, not in reach")
