import random

import pytest
from faults import generic_plan, judge, rates, schedule_recovery, targeted_plan
from pipeline import DEFECTS, EXPECTED, run_trial


def violations(defect, trials):
    out = []
    for t in trials:
        r = run_trial([defect] if defect else [], index=t.index, at=t.at, downtime=t.downtime)
        out += judge(EXPECTED, r["observed"], r["finished"])
    return set(out)


def plan():
    labels = run_trial()["trace"]
    return labels, targeted_plan(labels, len(labels))


def test_targeted_plan_hits_each_boundary_once():
    labels, trials = plan()
    hit = [run_trial(index=t.index)["label"] for t in trials]
    assert hit == labels, "HINT: one opportunity per boundary"
    assert len(targeted_plan(labels, 2 * len(labels) + 1)) == 2 * len(labels) + 1
    assert all(t.downtime <= 1 for t in trials)


def test_correct_pipeline_survives_every_boundary():
    labels, trials = plan()
    assert violations(None, trials) == set()


@pytest.mark.parametrize("defect,expected", [("D1", "lost:charge"), ("D2", "duplicate:charge"),
                                             ("D3", "lost:publish"), ("D4", "lost:refund")])
def test_oracle_names_the_damage(defect, expected):
    assert expected in violations(defect, plan()[1])


def test_judge():
    assert judge(EXPECTED, {"charge": 2, "publish": 0, "refund": 1}, False) == [
        "duplicate:charge", "lost:publish", "stuck"]
    assert judge(EXPECTED, EXPECTED, True) == []


def test_generic_plan_is_seeded_and_uniform():
    make = lambda seed: generic_plan(100.0, 2000, random.Random(seed), lambda r: r.uniform(1, 5))
    trials = make(1)
    assert trials == make(1) and trials != make(2)
    assert all(t.index is None and 0 <= t.at < 100 and 1 <= t.downtime <= 5 for t in trials)
    assert 0.45 < sum(t.at < 50 for t in trials) / len(trials) < 0.55


def test_opportunity_denominators():
    results = [(f"b{b}:{side}", b == 0 and side == 1 and n < 3)
               for b in range(6) for side in (0, 1) for n in range(20)]
    out = rates(results)
    assert (out["opportunities"], out["failures"], out["rate"]) == (240, 3, pytest.approx(0.0125))
    assert out["by_point"]["b0:1"] == (3, 20), "HINT: Lesson 14.5 Guided Practice (a)"


def test_recovery_queue():
    assert schedule_recovery([3, 1, 1, 1], 2) == [3, 1, 2, 3], "HINT: the earliest free slot"
    one = 615 / 5000 + 794.5 / 1024 / 20
    assert max(schedule_recovery([one] * 4000, 16)) == pytest.approx(40.4, abs=0.1)


def test_every_defect_is_listed():
    assert DEFECTS == ("D1", "D2", "D3", "D4", "D5")
