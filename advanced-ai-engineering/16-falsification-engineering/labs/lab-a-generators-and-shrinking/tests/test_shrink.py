import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import oracle
import shrink as sh
from generators import gen_constructive, in_domain
from payments import open_account, read, run, transfer
from traces import F16_ORIGINAL, PRACTICE

H = "HINT: does the smaller case fail for the same adjudicated reason, with the same receiver-side effects?"
DUP = oracle.Signature("INV-ONE-EFFECT", "ack_lost_after_commit", 2)


def test_f16_minimizes_to_the_readme_trace():
    r = sh.shrink(F16_ORIGINAL, DUP)
    assert r.trace == (open_account("B"), transfer("i1", "B", 1, ("ack_lost", "none"))), H
    assert r.accepted == 8, "HINT: Lesson 16.2 counts the accepted steps; restart from the top after each."
    assert r.predicate_calls == len(r.log) and r.accepted == sum(e["verdict"] == "accepted" for e in r.log), H
    assert r.predicate_calls > r.accepted
    assert {"out_of_domain", "no_failure", "different_signature"} <= {e["verdict"] for e in r.log}, H
    assert all(e["verdict"] in sh.VERDICTS and e["op"] for e in r.log)


def test_practice_trace():
    r = sh.shrink(PRACTICE, DUP)
    assert r.trace == (open_account("B"), transfer("i2", "B", 1, ("ack_lost", "none"))), H


def test_naive_shrinker_leaves_the_domain():
    r = sh.shrink_any_failure(F16_ORIGINAL)
    out = run(r.trace)
    assert len(r.trace) == 1 and out.harness_error == "NO_ACCOUNT" and not out.ledger, \
        "HINT: the naive rule treats a broken harness as a failing test."
    assert not in_domain(r.trace)


def test_a_wider_domain_can_be_passed_in():
    wide = (open_account("B"), transfer("i1", "B", 9, ("dup_late", "none")),
            transfer("i2", "B", 9, ("crash_mid", "none")))
    target = oracle.Signature("INV-ONE-EFFECT", "crash_between", 2)
    r = sh.shrink(wide, target, domain=lambda t: any(s.kind == "open" for s in t))
    assert r.trace == (open_account("B"), transfer("i2", "B", 1, ("crash_mid", "none"))), \
        "HINT: use the domain you are given, and order faults as payments.ALL_FAULTS."
    with pytest.raises(ValueError):
        sh.shrink(wide, target)


def test_start_must_show_target():
    with pytest.raises(ValueError):
        sh.shrink((open_account("B"),), DUP)


def test_replay_counts_every_run():
    mini = (open_account("B"), transfer("i1", "B", 1, ("ack_lost", "none")))
    assert sh.replay(mini, DUP) == 20
    calls = []

    def flaky(trace, config):
        calls.append(1)
        return run(trace if len(calls) % 4 else (open_account("B"),), config)

    assert sh.replay(mini, DUP, n=20, execute=flaky) == 15, "HINT: the denominator is every replay."


@settings(max_examples=60, deadline=None, derandomize=True, database=None)
@given(st.integers(0, 100_000))
def test_shrunk_cases_are_valid_same_signature_and_locally_minimal(seed):
    trace = gen_constructive(np.random.default_rng(seed))
    target = oracle.signature(run(trace))
    assume(target is not None)
    r = sh.shrink(trace, target)
    assert in_domain(r.trace) and target in oracle.violations(run(r.trace)), H
    for i in range(len(r.trace)):
        cand = r.trace[:i] + r.trace[i + 1:]
        assert not (in_domain(cand) and target in oracle.violations(run(cand))), \
            "HINT: you stopped while a single deletion still worked."


def test_order_parameter_limits_operations():
    r = sh.shrink(F16_ORIGINAL, DUP, order=("delete",))
    assert [s.kind for s in r.trace] == ["open", "transfer"] and r.trace[1].amount == 59, H
    ops = [c for _, c in sh.candidates((open_account("B"), read("A")), order=("delete",))]
    assert ops == [(open_account("B"),), (read("A"),)], "HINT: last step is deleted first."
