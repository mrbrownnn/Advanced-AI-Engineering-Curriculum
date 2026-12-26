import numpy as np

import generators as g
from machine import find_duplicate_effect
from payments import open_account, run, transfer
from unconstrained import gen_unconstrained

H = "HINT: compare against each domain rule in the module docstring."


def test_in_domain_rules():
    o = open_account("B")
    ok = transfer("i1", "B", 100, ("ack_lost", "req_lost"), cancel_after=1)
    assert g.in_domain((o, ok)), H
    for bad in [(ok, o), (o, ok, ok), (o, transfer("i1", "B", 0)), (o, transfer("i1", "B", 101)),
                (o, transfer("i1", "B", 5, ("crash_mid", "none"))), (o, transfer("i1", "B", 5, ("none",))),
                (o, transfer("i1", "B", 5, cancel_after=2))]:
        assert not g.in_domain(bad), H


def test_constructive_is_valid_seeded_and_reaches_boundaries():
    rng = np.random.default_rng(7)
    traces = [g.gen_constructive(rng) for _ in range(600)]
    assert all(g.in_domain(t) and 1 <= len(t) <= 8 for t in traces), H
    rng2 = np.random.default_rng(7)
    assert traces[:50] == [g.gen_constructive(rng2) for _ in range(50)], "HINT: use only the rng you are given."
    reached = set().union(*(g.cells(t) for t in traces))
    assert reached == g.BOUNDARY_CELLS, f"HINT: unreached cells are non-claims: {sorted(g.BOUNDARY_CELLS - reached)}"


def test_cells_come_from_execution_not_from_text():
    t = (open_account("B"), transfer("i1", "B", 100, ("none", "ack_lost"), cancel_after=1))
    assert g.cells(t) == {"amount:100"}, "HINT: attempt 2 is never sent here, and no cancel happens."


def test_support_report():
    o = open_account("B")
    draws = [(transfer("i1", "B", 5),), (o, transfer("i1", "B", 1, ("ack_lost", "none"))), (o,)]
    r = g.support_report(draws)
    assert r["draws"] == 3 and abs(r["rejection_rate"] - 1 / 3) < 1e-9, H
    assert abs(r["failure_yield"] - 1 / 3) < 1e-9, "HINT: an invalid draw is not a failure, but you paid for it."
    assert r["boundary_hits"]["amount:1"] == 1 and r["boundary_hits"]["cancel"] == 0, H
    assert set(r["boundary_hits"]) == g.BOUNDARY_CELLS and r["boundary_reach"] == 2 / 8, H
    assert r["transitions"] == 1 and len(r["signatures"]) == 1, H
    rng = np.random.default_rng(1)
    assert g.support_report([gen_unconstrained(rng) for _ in range(300)])["rejection_rate"] > 0.3


def test_state_machine_finds_a_replayable_duplicate():
    a, b = find_duplicate_effect(seed=16), find_duplicate_effect(seed=16)
    assert a == b, "HINT: pin the seed and disable the example database."
    assert g.in_domain(a), "HINT: preconditions, not filtering after the fact."
    ids = [e.intent for e in run(a).ledger]
    assert len(ids) > len(set(ids)), "HINT: the returned trace must show two ledger entries for one intent."
