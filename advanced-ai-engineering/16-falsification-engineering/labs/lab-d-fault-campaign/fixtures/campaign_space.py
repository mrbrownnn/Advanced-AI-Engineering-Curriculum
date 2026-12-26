"""The declared search space, costs and policy weights of the campaign (synthetic).

Fixed before any result exists. Treat changes to these numbers as a new campaign.
"""
from __future__ import annotations

from payments import ALL_FAULTS, Config, open_account, transfer

TARGET = Config(ack_before_commit=True, dedupe_capacity=2)    # the build under test
ACCOUNT = "B"
TRANSFERS = (1, 2, 3)                                          # transfers per case, uniform

UNIFORM_WEIGHTS = {f: 1.0 for f in ALL_FAULTS}
RISK_WEIGHTS = {"none": 1.0, "req_lost": 1.0, "ack_lost": 4.0, "crash_mid": 4.0, "dup_late": 3.0}
UNIFORM_CANCEL_P = 0.25
RISK_CANCEL_P = 0.5

# Cost units: every transfer costs 1, each injected fault adds its own cost
# (a worker crash needs a restart, so it is the expensive one).
FAULT_COST = {"none": 0.0, "req_lost": 1.0, "ack_lost": 2.0, "crash_mid": 5.0, "dup_late": 3.0}

# Policy weights of the hazards, a risk decision and not a measurement.
SEVERITY = {"INV-ONE-EFFECT": 10, "INV-ACKED-IMPLIES-EFFECT": 10,
            "INV-NO-EFFECT-AFTER-CANCEL": 5, "INV-TERMINAL-KNOWN": 1}

# Assumed fault rates of normal traffic, used only for the workload sample.
WORKLOAD_RATES = {"none": 0.955, "req_lost": 0.02, "ack_lost": 0.02, "crash_mid": 0.002, "dup_late": 0.003}
WORKLOAD_CANCEL_P = 0.02


def random_case(rng, weights=UNIFORM_WEIGHTS, cancel_p=UNIFORM_CANCEL_P):
    """One case: open the account, then 1-3 transfers with weighted random faults."""
    names = list(weights)
    p = [weights[n] for n in names]
    total = sum(p)
    p = [x / total for x in p]
    steps = [open_account(ACCOUNT)]
    for i in range(int(rng.choice(TRANSFERS))):
        faults = tuple(names[rng.choice(len(names), p=p)] for _ in range(2))
        steps.append(transfer(f"i{i + 1}", ACCOUNT, 1 + i, faults, cancel_after=int(rng.random() < cancel_p)))
    return tuple(steps)


def cost(trace) -> float:
    """Cost of running a case. Faults written for an attempt are charged even if unused."""
    return sum(1 + sum(FAULT_COST[f] for f in s.faults) for s in trace if s.kind == "transfer")
