import json
import pathlib

import numpy as np
import pytest

import phases
import sharing
from gaps import gap_trace
from policy import Policy, Profile, choose, expected_cost, replay

PROFILES = json.loads((pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "profiles.json").read_text())
INF = float("inf")


def test_readme_phase_numbers():
    h = PROFILES["hydraserve_reported"]
    total, path = phases.critical_path(h["phases"])
    assert total == pytest.approx(44.7) and len(path) == 6, "HINT: a serial chain: Lesson 23.8 sum."
    assert 24.5 / total == pytest.approx(0.5481, abs=5e-5)
    assert phases.payload_bound(h["model_bytes"], h["network_bytes_per_s"]) == pytest.approx(6.25), \
        "HINT: 16 Gbps is 2e9 bytes per second."


def test_overlap_uses_the_longest_path():
    g = PROFILES["graph_dominated_synthetic"]["phases"]
    total, path = phases.critical_path(g)
    assert total == pytest.approx(54.6) and total < sum(p["seconds"] for p in g), "HINT: overlap is not additive."
    assert "fetch" in path and "library" not in path
    assert phases.saving_if_scaled(g, "library", 0.5) == 0, "HINT: off-path work saves nothing."
    assert phases.saving_if_scaled(g, "fetch", 0.5) == pytest.approx(1.5), "HINT: another path takes over."
    assert phases.saving_if_scaled(g, "graph_capture", 0.5) == pytest.approx(20)


def test_unfinished_and_invalid_graphs():
    bad = [{"name": "a", "seconds": 1, "after": []}, {"name": "b", "seconds": None, "after": ["a"]},
           {"name": "c", "seconds": 2, "after": ["b"]}]
    assert phases.critical_path(bad) == (None, ["a", "b"]), "HINT: a missing end is not zero seconds."
    for graph in ([{"name": "a", "seconds": 1, "after": ["a"]}], [{"name": "a", "seconds": 1, "after": ["z"]}],
                  [{"name": "a", "seconds": 1, "after": []}] * 2):
        with pytest.raises(ValueError):
            phases.critical_path(graph)


def test_readme_economics():
    assert expected_cost(1, 600, 0, 44.7) == pytest.approx(44.7)
    assert expected_cost(1, 600, INF, 44.7) == pytest.approx(600)
    assert expected_cost(1, 600, INF, 1844.7) == pytest.approx(600) and expected_cost(1, 600, 0, 1844.7) > 600


def test_replay_keeps_costs_and_outcomes_apart():
    prof = Profile(start_s=40, wake_s=5, sleep_rate=0.25, harm=100, hard_limit_s=30, max_hard_share=0.1)
    r = replay([10, 100], Policy("zero", 20), prof)
    assert (r["idle_cost"], r["cold_penalty"], r["cold"]) == (30, 140, 1), "HINT: warm for K, then zero."
    assert r["hard_share"] == 0.5 and not r["feasible"]
    s = replay([10, 100], Policy("sleep", 20), prof)
    assert (s["idle_cost"], s["cold_penalty"]) == (50, 105), "HINT: sleep still costs something."
    assert s["feasible"]


def test_slow_and_unfinished_starts_stay_offered():
    slow = replay([100] * 4, Policy("zero", 0), Profile(start_s=90, wake_s=1))
    assert (slow["offered"], slow["timeouts"], slow["unfinished"], slow["cold_penalty"]) == (4, 4, 0, 240)
    dead = replay([100] * 4, Policy("zero", 0), Profile(start_s=None, wake_s=1))
    assert (dead["offered"], dead["timeouts"], dead["unfinished"]) == (4, 4, 4), \
        "HINT: a start that never completes is still a user waiting."


def test_replay_matches_theory_on_exponential_gaps():
    gaps = gap_trace("exponential", 40_000, 600, seed=1)
    r = replay(gaps, Policy("zero", 300), Profile(start_s=44.7, wake_s=1, harm=1800, timeout_s=1e9))
    want = expected_cost(1, 600, 300, 1844.7)
    assert r["total_cost"] / len(gaps) == pytest.approx(want, rel=0.03), "HINT: penalty = c * wait + harm."


def test_gate_beats_cost():
    policies = [Policy("zero", 0), Policy("zero", INF)]
    gaps = np.full(100, 600.0)
    cheap = choose(gaps, policies, Profile(start_s=44.7, wake_s=1))
    assert cheap[0].keep_alive_s == 0
    gated = choose(gaps, policies, Profile(start_s=44.7, wake_s=1, max_hard_share=0.01))
    assert gated[0].keep_alive_s == INF, "HINT: a hard SLO is not a price."
    assert choose(gaps, policies[:1], Profile(start_s=44.7, wake_s=1, max_hard_share=0.01)) is None


def test_sharing_matrix_matches_the_lesson():
    assert sharing.acceptable("mig", ["memory_isolation", "fault_containment"])
    assert sharing.acceptable("mps", ["memory_isolation"])
    assert not sharing.acceptable("mps", ["fault_containment"]), "HINT: address spaces are not a failure domain."
    assert not sharing.acceptable("time_slicing", ["memory_isolation"])
    assert sharing.MATRIX["time_slicing"]["container_metrics"] is False
    assert sharing.MATRIX["mig"]["container_metrics"] is None, "HINT: record what the lesson does not state."
    assert not sharing.acceptable("mps", ["container_metrics"])
    assert sharing.model_fits(14, 6, 2, 22) and not sharing.model_fits(14, 6, 2, 21), "HINT: KV and overhead too."


def test_sleep_plan_guards():
    good = ["serving", "admission_stopped", "drained", "sleeping", "waking", "ready", "serving"]
    assert sharing.check_plan(good, endpoints_public=False) == []
    assert sharing.check_plan(good, endpoints_public=True) == ["public_endpoint"]
    for skip in (1, 2, 5):
        assert "bad_transition" in sharing.check_plan(good[:skip] + good[skip + 1:], False), \
            "HINT: stop admission, drain, then sleep; check readiness before serving."
