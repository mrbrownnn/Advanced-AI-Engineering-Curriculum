"""Lab D: ledger, equal-budget comparison, loaded metrics (Lessons 6.5 and 6.6)."""
import math

import pytest

from policy_eval import compare, outcome_ledger, replay, slo_report, uniform_mix
from serving import serve
from workload import Outcome, Request

HL = "HINT: which work executed, and which work lay on the dependency path?"
HB = "HINT: freeze the aggregate work first. Does the gain survive?"


def test_worked_example_ledger():
    d = [2.0, 2.4, 3.1, 2.7]
    four, two = outcome_ledger(d, .5, .1, 4), outcome_ledger(d, .5, .1, 2)
    assert four["accelerator_s"] == pytest.approx(10.7) == two["accelerator_s"], f"{HL} Host time is separate."
    assert four["path_s"] == pytest.approx(3.7) and two["path_s"] == pytest.approx(5.7), HL
    p = [1.5, 2.2, 1.9]
    assert outcome_ledger(p, .4, .05, 3)["path_s"] == pytest.approx(2.65), HL
    assert outcome_ledger(p, .4, .05, 1)["path_s"] == pytest.approx(6.05), HL


def _log(rows):
    """rows: (count, group, {strategy: (n_correct, work)})"""
    out = []
    for n, group, strat in rows:
        for i in range(n):
            out.append(Request(len(out), 0.0, group, {}, {s: Outcome(i < c, (w,), 0.0) for s, (c, w) in strat.items()}, {}))
    return out


def test_readme_routing_replay():
    log = _log([(300, "easy", {"k1": (270, 1.), "k3": (276, 3.)}),
                (200, "hard", {"k3": (80, 3.), "k6": (110, 6.), "k8": (116, 8.)})])
    run = lambda e, h: replay(log, {r.request_id: e if r.group == "easy" else h for r in log})  # noqa: E731
    uni, equal, more = run("k3", "k3"), run("k1", "k6"), run("k1", "k8")
    assert [x["accuracy"] for x in (uni, equal, more)] == pytest.approx([.712, .760, .772]), "HINT: weight by requests."
    assert [x["work"] for x in (uni, equal, more)] == pytest.approx([3.0, 3.0, 3.8]), HB
    assert equal["routes"]["k6"] == pytest.approx({"n": 200, "accuracy": .55, "work": 6.0}), "HINT: account per route."
    c = compare(equal, uni)
    assert c["gain"] == pytest.approx(.048) and c["equal_budget"] and c["creditable"], HB
    assert not compare(more, uni)["equal_budget"] and not compare(more, uni)["creditable"], HB
    strict = compare(equal, uni, max_group_drop=.01)
    assert strict["regressed"] == ["easy"] and not strict["creditable"], \
        "HINT: the average can improve while one protected group gets worse."


def test_uniform_mix_is_the_strongest_feature_free_policy():
    H = "HINT: a coin flip between two strategies reaches any spend between them. Search all pairs."
    pts = {"a": (1.0, .5), "b": (3.0, .6), "c": (5.0, .9)}
    m = uniform_mix(pts, 3.0)
    assert m == pytest.approx({"a": .5, "c": .5}), f"Mixing a and c gives 0.70, plain b gives 0.60. {H}"
    assert uniform_mix(pts, 9.0) == pytest.approx({"c": 1.0}), H
    assert uniform_mix({"a": (1.0, .5), "bad": (2.0, .4)}, 1.7) == pytest.approx({"a": 1.0}), \
        "HINT: a uniform policy need not spend its whole budget."
    with pytest.raises(ValueError):
        uniform_mix(pts, .5)


def _rec(finish, executed, correct, arrival=0.0):
    return {"arrival_s": arrival, "finish_s": finish, "executed_s": executed, "correct": correct}


def test_slo_report():
    H = "HINT: a cancelled request delivers nothing, still costs what it executed, and must stay in the tail."
    recs = [_rec(2.0, 1.0, True), _rec(4.0, 1.0, False, 1.0), _rec(None, 2.0, True), _rec(2.0, 1.0, True, 1.0)]
    r = slo_report(recs, 4.0)
    assert r["goodput_rps"] == pytest.approx(.5) and r["accuracy_all"] == pytest.approx(.5), H
    assert r["delivered"] == pytest.approx(.75) and r["waste_share"] == pytest.approx(.4), H
    assert r["p95_latency_s"] == math.inf, H
    many = [_rec(float(i), 1.0, True) for i in range(1, 101)]
    assert slo_report(many, 1.0)["p95_latency_s"] == 95.0, "HINT: nearest rank: the ceil(0.95 n)-th smallest latency."
    assert slo_report([_rec(None, 0.0, False)], 1.0)["waste_share"] == 0, "HINT: nothing executed, nothing wasted."


def test_idle_service_agrees_with_your_critical_path():
    o = Outcome(True, (2.0, 2.4, 3.1, 2.7), .5)
    req = Request(0, 1.0, "g0", {}, {"s": o}, {})
    rec = serve([req], {0: "s"}, workers=2, deadline_s=50, orchestration_s=.1)[0]
    led = outcome_ledger(list(o.branches), o.verifier_s, .1, 2)
    assert rec["finish_s"] - 1.0 == pytest.approx(led["path_s"]) and rec["executed_s"] == pytest.approx(led["accelerator_s"]), HL


def test_cancelled_work_is_still_charged():
    req = Request(0, 0.0, "g0", {}, {"s": Outcome(True, (2.0, 5.0), .5)}, {})
    rec = serve([req], {0: "s"}, workers=2, deadline_s=3)
    r = slo_report(rec, 1.0)
    assert rec[0]["executed_s"] == pytest.approx(5.0) and r["waste_share"] == 1 and r["goodput_rps"] == 0, HL
