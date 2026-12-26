"""Lab D: leakage audit, value table, budgeted choice (Lesson 6.6)."""
import pytest

from router import audit_features, bin_of, choose_routes, fit_table
from workload import (ALLOWED_ROOTS, DECISION_MS, FEATURES, FORBIDDEN_ROOTS, LINEAGE, Outcome, Request)

HA = "HINT: ask two questions: could the router read it in time, and what was it computed from, all the way back?"
HB = "HINT: the budget is an average over requests. Which bins repay expensive work?"


def _audit(features, lineage):
    return audit_features(features, lineage, decision_ms=5, allowed_roots=frozenset({"req"}),
                          forbidden_roots=frozenset({"gold"}))


def _f(name, src, ms=0):
    return {"name": name, "available_ms": ms, "derived_from": src}


def test_audit_follows_lineage_and_time():
    lineage = {"a": ["b"], "b": ["req", "c"], "c": ["gold"], "loop": ["loop2"], "loop2": ["loop", "req"]}
    got = _audit([_f("ok", ["req"], 5), _f("late", ["req"], 5.1), _f("deep", ["a"]), _f("both", ["gold"], 9),
                  _f("cycle", ["loop"]), _f("odd", ["mystery"])], lineage)
    assert got == {"ok": [], "late": ["late"], "deep": ["leak"], "both": ["late", "leak"], "cycle": [],
                   "odd": ["unknown"]}, HA


def test_audit_of_the_lab_manifest():
    got = audit_features(FEATURES, LINEAGE, decision_ms=DECISION_MS, allowed_roots=ALLOWED_ROOTS,
                         forbidden_roots=FORBIDDEN_ROOTS)
    assert got["hardness_proxy"] == [], f"Labels of other, earlier requests are legitimate training data. {HA}"
    assert sum(not p for p in got.values()) == 2, f"Two features of the manifest are usable. {HA}"


def test_bins():
    assert [bin_of(v, [.3, .6]) for v in (0, .3, .59, .6, 1)] == [0, 1, 1, 2, 2], "HINT: an edge value goes up."


def _req(i, x, group="g0", **outcomes):
    return Request(i, 0.0, group, {"x": x}, {s: Outcome(*o) for s, o in outcomes.items()}, {})


def test_fit_table():
    train = [_req(0, .1, s=(True, (1.0, 2.0), .5)), _req(1, .2, s=(False, (2.0,), .5)), _req(2, .9, s=(True, (4.0,), 0.))]
    table, shares = fit_table(train, "x", [.5, .95])
    assert shares == pytest.approx({0: 2 / 3, 1: 1 / 3}), "HINT: shares are fractions of the training requests."
    assert table[0]["s"]["acc"] == pytest.approx(.5) and table[0]["s"]["work"] == pytest.approx(3.0), \
        "HINT: charge every branch and the verifier pass."
    assert set(table) == {0, 1}, "HINT: a bin nobody visited has no estimate."


README = {"easy": {"k1": {"acc": .90, "work": 1}, "k3": {"acc": .92, "work": 3}},
          "hard": {"k3": {"acc": .40, "work": 3}, "k6": {"acc": .55, "work": 6}, "k8": {"acc": .58, "work": 8}}}
SHARES = {"easy": .6, "hard": .4}


def test_readme_routes():
    assert choose_routes(README, SHARES, 3.0) == {"easy": "k1", "hard": "k6"}, HB
    assert choose_routes(README, SHARES, 3.8) == {"easy": "k1", "hard": "k8"}, HB
    assert choose_routes(README, SHARES, 99) == {"easy": "k3", "hard": "k8"}, HB
    with pytest.raises(ValueError):
        choose_routes(README, SHARES, 1.0)


def test_routes_do_not_buy_useless_work():
    t = {0: {"cheap": {"acc": .5, "work": 1}, "dear": {"acc": .5, "work": 5}}}
    assert choose_routes(t, {0: 1.0}, 10) == {0: "cheap"}, "HINT: equal accuracy at more work is waste."
