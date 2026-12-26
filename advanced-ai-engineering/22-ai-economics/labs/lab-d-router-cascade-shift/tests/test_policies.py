import math

import pytest
from policies import always_strong, calibrate_threshold, cascade, route_strong, router
from tasks import Costs, Task

C = Costs()


def task(weak=True, strong=True, u=0.5, t=0.9, f=0.2, score=0.4):
    return Task(False, weak, strong, u, t, f, score, 1.0, 0.25, 3.0)


def test_route_rule():
    assert route_strong(0.5, 0.5) and not route_strong(0.499, 0.5), "HINT: ties go strong"
    for bad in (None, math.nan, -0.1, 1.2):
        assert route_strong(bad, 0.9), "HINT: an unusable estimate must not pick the cheap model"
    with pytest.raises(ValueError):
        route_strong(0.5, 1.5)


def test_calibration_is_a_share_of_calls():
    scores = [i / 100 for i in range(100)]
    for share in (0.0, 0.1, 0.5, 1.0):
        th = calibrate_threshold(scores, share)
        assert sum(route_strong(s, th) for s in scores) == round(share * 100), "HINT: count the strong calls"
    with pytest.raises(ValueError):
        calibrate_threshold([], 0.5)


def test_router_pays_one_model():
    weak = router(task(weak=False, score=0.1), C, 0.5)
    assert (weak.success, weak.used_strong, weak.latency_s) == (False, False, 1.0)
    assert weak.cost == pytest.approx(C.router + C.weak), "HINT: router plus the chosen model"
    strong = router(task(score=0.8), C, 0.5)
    assert strong.cost == pytest.approx(C.router + C.strong) and strong.latency_s == 3.0
    assert always_strong(task(), C).cost == C.strong


def test_cascade_paths():
    ok = cascade(task(u=0.89), C)
    assert (ok.success, ok.used_strong, ok.wrong_accepted, ok.latency_s) == (True, False, False, 1.25)
    assert ok.cost == pytest.approx(C.weak + C.verifier), "HINT: every task pays both"
    bad = cascade(task(weak=False, u=0.19), C)
    assert (bad.success, bad.wrong_accepted) == (False, True), "HINT: a false accept ends the task"
    up = cascade(task(weak=False, u=0.2), C)
    assert up.used_strong and up.success and up.latency_s == 4.25, "HINT: escalated latency has all stages"
    assert up.cost == pytest.approx(C.weak + C.verifier + C.strong)
    lost = cascade(task(strong=False, u=0.95), C)
    assert lost.used_strong and not lost.success, "HINT: a correct weak answer can be thrown away"
