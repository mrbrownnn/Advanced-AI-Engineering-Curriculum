"""The naive generator: draws every field independently and does not know the domain.

Provided as the baseline. "Filter-heavy" generation means: draw from this, throw
away what is outside the domain.
"""
from payments import DOMAIN_FAULTS, Step

KINDS = ("open", "read", "note", "transfer")
ACCOUNTS = ("A", "B", "C")


def gen_unconstrained(rng, max_steps: int = 8):
    """rng is a numpy Generator. Returns a trace that is often outside the domain."""
    steps = []
    for _ in range(int(rng.integers(1, max_steps + 1))):
        kind = KINDS[rng.integers(len(KINDS))]
        account = ACCOUNTS[rng.integers(len(ACCOUNTS))]
        if kind == "open":
            steps.append(Step("open", account=account))
        elif kind == "read":
            steps.append(Step("read", account=account))
        elif kind == "note":
            steps.append(Step("note", text="xy"[rng.integers(2)]))
        else:
            steps.append(Step(
                "transfer", account=account, intent=f"i{rng.integers(1, 5)}",
                amount=int(rng.integers(0, 121)),
                faults=tuple(DOMAIN_FAULTS[rng.integers(3)] for _ in range(2)),
                cancel_after=int(rng.integers(2)),
            ))
    return tuple(steps)
