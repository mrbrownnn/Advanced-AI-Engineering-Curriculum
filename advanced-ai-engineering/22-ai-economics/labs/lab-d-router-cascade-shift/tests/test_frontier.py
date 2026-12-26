import json
import pathlib

import pytest
from frontier import cascade_model, paired_difference, select, summarize
from policies import Outcome, cascade
from tasks import Costs, Mix, make_tasks

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson226_options.json").read_text())


def test_lesson_22_5_worked_example():
    m = cascade_model(0.70, 0.90, 0.20, 0.88, 0.0006, 0.0002, 0.006)
    assert m["escalation"] == pytest.approx(0.31) and m["cost"] == pytest.approx(0.00266)
    assert m["success"] == pytest.approx(0.9028) and m["wrong_accepted"] == pytest.approx(0.06)
    assert m["cost"] / m["success"] == pytest.approx(0.002946, abs=1e-6)


def test_summary():
    rows = [Outcome(i < 18, 0.01, float(20 - i), i % 2 == 0, i == 19) for i in range(20)]
    s = summarize(rows)
    assert s["cps"] == pytest.approx(0.2 / 18), "HINT: failed tasks still cost money"
    assert (s["success"], s["p95_s"], s["strong_share"], s["wrong_accepted"]) == (0.9, 19.0, 0.5, 1), \
        "HINT: nearest-rank P95"
    assert s["interval"][0] < 0.9 < s["interval"][1]
    with pytest.raises(ValueError):
        summarize([])


def test_paired_interval_uses_pairs():
    a = [Outcome(i % 2 == 0, 0, 0, False) for i in range(100)]
    b = [Outcome(i % 2 == 0 and i != 0, 0, 0, False) for i in range(100)]
    mean, lo, hi = paired_difference(a, b)
    assert mean == pytest.approx(0.01)
    assert hi - lo == pytest.approx(2 * 1.96 * 0.01, abs=1e-6), "HINT: interval of the differences"
    with pytest.raises(ValueError):
        paired_difference(a, b[:-1])


def test_simulation_matches_the_model_when_classes_are_alike():
    mix = Mix(hard_share=0.0, weak_easy=0.7, strong_easy=0.88, f_easy=0.2)
    s = summarize([cascade(t, Costs()) for t in make_tasks(20000, mix)])
    m = cascade_model(0.7, 0.9, 0.2, 0.88, 0.0006, 0.0002, 0.006)
    assert s["strong_share"] == pytest.approx(m["escalation"], abs=0.01)
    assert s["success"] == pytest.approx(m["success"], abs=0.01)
    assert s["cost_per_task"] == pytest.approx(m["cost"], rel=0.02)


def test_lesson_22_6_gates_then_ranks():
    r = select(FIX["options"], FIX["success_floor"], FIX["latency_ceiling_s"])
    assert r["winner"] == "cached-router" and r["feasible"] == ["cached-router", "self-hosted"]
    assert r["rejected"] == {"always-cheap": ["quality"], "cascade": ["latency"]}, \
        "HINT: a bound equal to the floor passes"


def test_gate_edges():
    base = {"name": "x", "success_lcb": 0.9, "p95_s": 2.5, "cps": 1.0, "capacity": 5, "peak": 5}
    assert select([base], 0.9, 2.5)["winner"] == "x", "HINT: inclusive bounds"
    bad = {**base, "success_lcb": 0.1, "p95_s": 9, "policy_ok": False, "capacity": 4, "cps": 0.0}
    r = select([bad], 0.9, 2.5)
    assert r["winner"] is None and r["rejected"]["x"] == ["quality", "latency", "policy", "capacity"]
