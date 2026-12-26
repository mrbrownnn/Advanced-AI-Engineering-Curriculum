import pytest

import calculator as calc
from autoscaler import HpaController, KpaController, summarize
from cluster import Scenario, needed_pods, simulate


def test_readme_hpa_numbers():
    assert calc.hpa_recommend([7] * 4, 5) == 6, "HINT: Lesson 23.7 ratio 1.4."
    assert calc.hpa_recommend([5.4] * 4, 5) == 4, "HINT: inside the tolerance band."
    assert calc.hpa_recommend([7] * 4 + [None] * 2, 5) == 6, "HINT: two loading pods reverse the direction: no change."
    assert calc.hpa_recommend([7] * 4 + [None], 5) == 6, "HINT: 28/5/5 = 1.12 still scales up."
    assert calc.hpa_recommend([None] * 3, 5) == 3


def test_hpa_band_edges_and_scale_down():
    assert calc.hpa_recommend([5.5] * 4, 5) == 4 == calc.hpa_recommend([4.5] * 4, 5), "HINT: the band is inclusive."
    assert calc.hpa_recommend([5.4] * 10, 5, tol_up=0.05) == 11, "HINT: the two tolerances are separate."
    assert calc.hpa_recommend([1] * 4, 5) == 1
    assert calc.hpa_recommend([1] * 4 + [None] * 4, 5) == 5, "HINT: on scale-down a silent pod is assumed busy."
    with pytest.raises(ValueError):
        calc.hpa_recommend([1], 0)


def test_readme_transient_numbers():
    t = calc.time_to_capacity(30, 15, 45)
    q = calc.backlog(12, 10, t)
    assert (t, q) == (90, 180)
    assert calc.drain_time(q, 12, 15) == pytest.approx(60), "HINT: Lesson 23.7 drains with 3 req/s spare."
    with pytest.raises(ValueError):
        calc.drain_time(180, 12, 12)


def test_kpa_panic_enters_holds_and_exits():
    k = calc.KpaState(target=10, stable_window_s=60)
    assert k.step(0, 40, 40, ready=4) == 4
    assert k.step(5, 50, 120, ready=4) == 12, "HINT: 12 wanted on 4 ready is past the 200% threshold."
    assert k.step(10, 50, 30, ready=12) == 12, "HINT: panic does not scale down."
    assert k.step(64, 50, 30, ready=12) == 12
    assert k.step(65, 50, 30, ready=12) == 5, "HINT: a full calm stable window ends panic."


def test_controllers_stabilize_and_average():
    h = HpaController(target=5, stabilization_s=60)
    assert h.decide(0, [10] * 4) == 8
    assert h.decide(30, [1] * 8) == 8, "HINT: hold the highest recent recommendation."
    assert h.decide(60, [1] * 8) == 2
    k = KpaController(target=10, stable_window_s=60, panic_window_s=6)
    assert k.decide(0, [10, 10, None]) == 2
    assert k.decide(30, [20, 20, 20, 20, 20, 20]) == 12, "HINT: the short window sees the jump first."


class Fixed:
    def __init__(self, n):
        self.n = n

    def decide(self, t, sample):
        return self.n


def test_no_pod_serves_before_startup_and_requests_conserve():
    s = Scenario(metric_delay_s=10, actuation_s=20, startup_s=40)
    out = simulate(s, Fixed(8), seed=1)
    first_more = next(r["t"] for r in out["timeline"] if r["current"] > 4)
    first_ready = next(r["t"] for r in out["timeline"] if r["ready"] > 4)
    assert (first_more, first_ready) == (80, 120)
    summarize(out, needed_pods(8), s.burst_start)
    bad = {"counts": {**out["counts"], "timeout": out["counts"]["timeout"] + 1}, "timeline": out["timeline"]}
    with pytest.raises(ValueError):
        summarize(bad, 8, s.burst_start)


def test_summary_and_your_controller_beats_doing_nothing():
    s = Scenario()
    still = summarize(simulate(s, Fixed(4), seed=2), needed_pods(8), s.burst_start)
    hpa = summarize(simulate(s, HpaController(3.5), seed=2), needed_pods(8), s.burst_start)
    assert still["time_to_capacity"] is None and still["offered_miss"] > 0.3
    assert hpa["time_to_capacity"] >= s.metric_delay_s + s.actuation_s + s.startup_s, \
        "HINT: capacity cannot arrive before detection, actuation and startup have all passed."
    assert hpa["offered_miss"] < still["offered_miss"]
    assert hpa["idle_replica_s"] == sum(r["current"] - r["useful"]
                                        for r in simulate(s, HpaController(3.5), seed=2)["timeline"])
