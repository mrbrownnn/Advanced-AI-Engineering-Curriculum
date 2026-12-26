import numpy as np
import pytest

import campaign as c
from campaign_space import SEVERITY, TARGET, cost
from oracle import violations
from payments import open_account, run, transfer
from sandbox import Sandbox

H = "HINT: read the function's contract again; which rule does this case exercise?"
DUP = (open_account("B"), transfer("i1", "B", 1, ("ack_lost", "none")))


def test_cells_separate_sent_from_written():
    t = (open_account("B"), transfer("i1", "B", 1, ("none", "crash_mid"), cancel_after=1))
    assert c.cells(t, run(t, TARGET)) == {("attempt", 1, "none"), ("pair", "none", "crash_mid"),
                                          ("cancel", "none"), ("transfers", 1)}, H


def test_policies():
    rng = np.random.default_rng(0)
    risk = [f for _ in range(400) for s in c.pick_risk(rng)[1:] for f in s.faults]
    assert risk.count("ack_lost") > 2 * risk.count("none"), "HINT: use the declared risk weights."
    covered = set()
    for _ in range(60):
        t = c.pick_coverage(rng, covered)
        covered |= c.cells(t, run(t, TARGET))
    assert len({x for x in covered if x[0] == "pair"}) == 25, "HINT: prefer the case that adds new cells."


def test_containment():
    box = Sandbox()
    r = c.run_contained(box, DUP)
    assert r["status"] == "ran" and r["violations"] and box.ledger == [] and box.executed == 1, H
    big = (open_account("B"),) + tuple(transfer(f"i{i}", "B", 1) for i in range(3))
    assert c.run_contained(box, big, max_effects=8)["status"] == "aborted" and box.executed == 1, \
        "HINT: the blast-radius check comes before the effect, not after."
    with pytest.raises(c.ContainmentError):
        c.run_contained(Sandbox(broken_cleanup=True), DUP)


def test_cleanup_runs_even_when_execution_raises():
    class Crashing(Sandbox):
        def execute(self, trace, config):
            super().execute(trace, config)
            raise RuntimeError("worker died")

    box = Crashing()
    with pytest.raises(RuntimeError):
        c.run_contained(box, DUP)
    assert box.ledger == [], "HINT: the failure path leaves effects behind too."


@pytest.mark.parametrize("policy", ["coverage", "risk"])
def test_campaign_accounting(policy):
    r = c.run_campaign(policy, 150, seed=4)
    assert r["cost"] == sum(x["cost"] for x in r["cases"]) <= 150, H
    assert all(x["cost"] == cost(x["trace"]) for x in r["cases"])
    assert r["cost"] > 150 - 34 and len(r["cases"]) > 3, "HINT: spend the budget you declared."
    assert all(x["status"] == "ran" for x in r["cases"]), "HINT: every case of the declared space fits max_effects=9."
    assert r["clusters"] and any(not x["clusters"] for x in c.run_campaign(policy, 400, 1)["cases"]), \
        "HINT: clean cases stay in the log; they are the denominator."
    for cluster, trace in r["clusters"].items():
        assert cluster in {(s.invariant, s.boundary) for s in violations(run(trace, TARGET))}, \
            "HINT: a ledger case must replay to its own cluster."
    assert c.run_campaign(policy, 150, seed=4) == r, "HINT: one seeded rng, no other randomness."


def test_a_long_campaign_reaches_the_crash_window():
    found = c.run_campaign("risk", 2000, seed=0)["clusters"]
    assert ("INV-ACKED-IMPLIES-EFFECT", "crash_between") in found, "HINT: which build are you testing?"


def test_yield_examples_of_lesson_16_6():
    low, crit = {"a": 1, "b": 1}, {"a": 1, "b": 1, "c": 10}
    assert c.weighted_yield(["a", "b"] * 10, low, 1) == 2.0, "HINT: duplicates of a cluster count once."
    assert c.weighted_yield(["a", "b", "c", "c"], crit, 2) == 6.0, H
    assert c.weighted_yield("wxyz", {"w": 1, "x": 1, "y": 1, "z": 5}, 3) == pytest.approx(8 / 3), H
    keys = [("INV-ONE-EFFECT", "x"), ("INV-TERMINAL-KNOWN", "y")]
    assert c.severity_weights(keys) == {keys[0]: SEVERITY["INV-ONE-EFFECT"], keys[1]: 1}, H


def test_workload_sample():
    a = c.workload_estimate(1500, seed=1)
    assert a == c.workload_estimate(1500, seed=1) and a["n"] == 1500, H
    lo, hi = a["interval"]
    assert lo < a["k"] / a["n"] < hi < 0.2, "HINT: normal traffic, not the search distribution."


def test_ledger_entry_requires_every_field():
    full = {f: "x" for f in c.LEDGER_FIELDS}
    assert c.ledger_entry(**full) == full
    for missing in ({**full, "owner": ""}, {k: v for k, v in full.items() if k != "owner"}):
        with pytest.raises(ValueError, match="owner"):
            c.ledger_entry(**missing)
