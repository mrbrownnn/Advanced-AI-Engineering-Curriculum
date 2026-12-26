"""Domain check, constructive generator and support report. You write these.

Domain (Lesson 16.2, plus cancel):
    every transfer's account was opened earlier in the trace;
    intent ids are unique; amount is 1..100;
    exactly two faults, each in payments.DOMAIN_FAULTS; cancel_after is 0 or 1.
"""
from __future__ import annotations

from oracle import signature
from payments import AMOUNT_RANGE, DOMAIN_FAULTS, note, open_account, read, run, transfer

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
    opened, intents = set(), set()
    for s in trace:
        if s.kind == "open":
            opened.add(s.account)
        elif s.kind == "transfer":
            if (s.account not in opened or s.intent in intents
                    or not AMOUNT_RANGE[0] <= s.amount <= AMOUNT_RANGE[1]
                    or len(s.faults) != 2 or any(f not in DOMAIN_FAULTS for f in s.faults)
                    or s.cancel_after not in (0, 1)):
                return False
            intents.add(s.intent)
    return True


def gen_constructive(rng, max_steps: int = 8):
    """One in-domain trace of 1..max_steps steps, drawn with numpy Generator rng.

    Never draws and rejects. Uses only rng for randomness. Should reach the
    BOUNDARY_CELLS often: uniform amounts rarely hit the ends.
    """
    accounts = ("A", "B", "C")
    steps, opened, intents = [], [], 0
    for _ in range(int(rng.integers(1, max_steps + 1))):
        kinds = ["open", "read", "note"] + (["transfer"] * 3 if opened else [])
        kind = kinds[rng.integers(len(kinds))]
        if kind == "open":
            account = accounts[rng.integers(len(accounts))]
            opened.append(account)
            steps.append(open_account(account))
        elif kind == "read":
            steps.append(read(accounts[rng.integers(len(accounts))]))
        elif kind == "note":
            steps.append(note("xy"[rng.integers(2)]))
        else:
            intents += 1
            pick = rng.integers(6)
            amount = 1 if pick == 0 else 100 if pick == 1 else int(rng.integers(1, 101))
            faults = tuple(DOMAIN_FAULTS[rng.integers(3)] for _ in range(2))
            steps.append(transfer(f"i{intents}", opened[rng.integers(len(opened))], amount,
                                  faults, cancel_after=int(rng.integers(4) == 0)))
    return tuple(steps)


def cells(trace) -> set[str]:
    """The BOUNDARY_CELLS that executing this in-domain trace reaches."""
    events = run(trace).events
    found = {f"attempt{e[2]}:{e[3]}" for e in events if e[0] == "send"}
    if any(e[0] == "cancel" for e in events):
        found.add("cancel")
    transfers = [s for s in trace if s.kind == "transfer"]
    found |= {f"amount:{s.amount}" for s in transfers}
    if len({s.account for s in transfers}) < len(transfers):
        found.add("two_intents_one_account")
    return found & BOUNDARY_CELLS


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
    valid = [t for t in draws if in_domain(t)]
    hits = {c: 0 for c in sorted(BOUNDARY_CELLS)}
    pairs, signatures, failures = set(), set(), 0
    for t in valid:
        for c in cells(t):
            hits[c] += 1
        pairs |= {(a.kind, b.kind) for a, b in zip(t, t[1:])}
        found = signature(run(t))
        if found:
            failures += 1
            signatures.add(tuple(found))
    n = len(draws)
    return {"draws": n, "rejection_rate": (n - len(valid)) / n, "boundary_hits": hits,
            "boundary_reach": sum(v > 0 for v in hits.values()) / len(hits),
            "transitions": len(pairs), "failure_yield": failures / n,
            "signatures": sorted(signatures)}
