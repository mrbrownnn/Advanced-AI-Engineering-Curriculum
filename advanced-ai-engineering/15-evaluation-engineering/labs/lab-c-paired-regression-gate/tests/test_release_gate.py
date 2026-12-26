import numpy as np
import pytest

import simc
from release_gate import (adjusted_alpha, block_bootstrap, block_effects, decide, gate_state,
                          paired_effects, planning_blocks, rerun_pass_probability, run_gate,
                          sign_test, simulate_pass_rate, t_interval)


def gates(rec, name):
    return rec["gates"][name]


def test_r15():
    rows = simc.load("r15")
    rec = run_gate(rows, simc.CONTRACT)
    p, t4 = gates(rec, "primary"), gates(rec, "T4")
    assert p["mean"] == pytest.approx(0.25) and p["blocks"] == 10, "HINT: how many independent users?"
    assert (p["low"], p["high"]) == pytest.approx((-0.087, 0.587), abs=1e-3)
    assert (t4["low"], t4["high"]) == pytest.approx((-0.506, 0.306), abs=1e-3), "HINT: this gate reads only T4."
    assert (p["state"], t4["state"], rec["decision"]) == ("undetermined", "undetermined", "INCONCLUSIVE")
    d = paired_effects(rows)
    assert t_interval(d)[1:] == pytest.approx((0.062, 0.438), abs=1e-3), "HINT: the row interval, for contrast."
    assert sign_test([r["b"] - r["a"] for r in rows if r["slice"] == "T4"]) == pytest.approx(1.0)


def test_p15_is_hold_despite_positive_mean():
    rec = run_gate(simc.load("p15"), simc.CONTRACT)
    p, t4 = gates(rec, "primary"), gates(rec, "T4")
    assert p["mean"] == pytest.approx(0.396, abs=1e-3) and p["state"] == "pass"
    assert (p["low"], p["high"]) == pytest.approx((0.270, 0.522), abs=1e-3)
    assert (t4["low"], t4["high"]) == pytest.approx((-0.911, -0.256), abs=1e-3)
    assert rec["decision"] == "HOLD", "HINT: may a gain elsewhere pay for a refuted critical slice?"
    d = paired_effects(simc.load("p15"))
    assert t_interval(d)[1:] == pytest.approx((0.182, 0.610), abs=1e-3)


def test_states_and_decision():
    assert [gate_state(*g, 0.05) for g in ((0.05, 0.2), (0.0, 0.04), (0.0, 0.2))] == ["pass", "refuted", "undetermined"]
    assert gate_state(-0.05, 0.1, -0.05) == "pass"
    assert decide(["pass", "pass"]) == "RELEASE" and decide(["pass", "undetermined"]) == "INCONCLUSIVE"
    assert decide(["undetermined", "refuted"]) == "HOLD" and decide(["pass"], violations=1) == "HOLD", \
        "HINT: hard constraints need no interval."
    assert decide([]) == "INCONCLUSIVE"


def test_bootstrap_spread_matches_exact_value():
    rows = simc.load("r15")
    d, blocks = paired_effects(rows), [r["block"] for r in rows]
    b = block_bootstrap(d, blocks, n_boot=200_000, seed=15)
    assert b["sd"] == pytest.approx(0.1414, abs=0.002), "HINT: compare with sqrt((G-1)/G) * s_b / sqrt(G)."
    assert (b["low"], b["high"]) == pytest.approx((-0.025, 0.525), abs=0.026)
    r = block_bootstrap(d, range(len(d)), n_boot=200_000, seed=15)
    assert r["sd"] == pytest.approx(0.0919, abs=0.002)
    assert (r["low"], r["high"]) == pytest.approx((0.075, 0.425), abs=0.026)
    assert block_bootstrap(d, blocks, 500, seed=3) == block_bootstrap(d, blocks, 500, seed=3)


def test_repeats_and_unequal_blocks():
    assert block_effects([1, 1, 1, 0], ["u"] * 4, ["x", "x", "x", "y"]).tolist() == [0.5], \
        "HINT: repeats of one item are not new items."
    assert block_effects([1, 1, 0], ["b", "b", "a"]).tolist() == [0.0, 1.0]
    uneven = [{"block": f"u{u}", "item": i, "slice": "s", "a": 0, "b": b}
              for u in range(3) for i, b, n in (("x", 1, 3), ("y", 0, 1)) for _ in range(n)]
    rec = run_gate(uneven, {"epsilon": 0.0, "critical_slices": {"s": 0.0}, "alpha": 0.05, "planned_looks": 1})
    assert [gates(rec, g)["mean"] for g in ("primary", "s")] == [0.5, 0.5], \
        "HINT: an item run three times is still one item."
    rows = simc.load("r15")
    doubled = rows + [dict(r) for r in rows]
    a, b = run_gate(rows, simc.CONTRACT), run_gate(doubled, simc.CONTRACT)
    assert gates(a, "primary")["low"] == pytest.approx(gates(b, "primary")["low"]), "HINT: copying rows adds nothing."


def test_missing_outcomes_stay_in():
    rows = [{"block": "u", "item": i, "slice": "s", "a": 1, "b": b} for i, b in enumerate([1, None, 0])]
    assert paired_effects(rows).tolist() == [0, -1, -1], "HINT: success-only deletion hides failures."
    p15 = simc.load("p15")
    broken = [dict(r, b=None) if r["slice"] == "T4" else r for r in p15]
    assert gates(run_gate(broken, simc.CONTRACT), "T4")["blocks"] == 12


def test_slice_uses_only_its_own_blocks():
    rows = simc.load("p15")
    extra = rows + [{"block": f"N{i}", "item": "T1", "slice": "T1", "a": 0, "b": 1} for i in range(20)]
    a, b = run_gate(rows, simc.CONTRACT), run_gate(extra, simc.CONTRACT)
    assert gates(a, "T4") == gates(b, "T4"), "HINT: users without T4 say nothing about T4."
    none = run_gate([r for r in rows if r["slice"] != "T4"], simc.CONTRACT)
    assert gates(none, "T4")["state"] == "undetermined" and none["decision"] == "INCONCLUSIVE", \
        "HINT: no evidence is not a pass."


def test_record_looks_and_violations():
    rows = simc.load("r15")
    two = dict(simc.CONTRACT, planned_looks=2)
    rec = run_gate(rows, two, look=2)
    assert rec["alpha_used"] == pytest.approx(0.025)
    assert (gates(rec, "primary")["low"], gates(rec, "primary")["high"]) == pytest.approx((-0.150, 0.650), abs=1e-3)
    assert rec["contract_hash"] != run_gate(rows, simc.CONTRACT)["contract_hash"]
    assert len(rec["block_effects"]) == 10 and rec["method"] == "block t"
    for look in (0, 2):
        with pytest.raises(ValueError):
            run_gate(rows, simc.CONTRACT, look=look)
    bad = [dict(rows[0], violation=True)] + rows[1:]
    assert run_gate(bad, simc.CONTRACT)["decision"] == "HOLD"


def test_multiplicity_reruns_planning():
    assert adjusted_alpha(0.05, any_of=5) == pytest.approx(0.01)
    assert rerun_pass_probability(5) == pytest.approx(0.119, abs=1e-3)
    assert rerun_pass_probability(10) == pytest.approx(0.224, abs=1e-3)
    s = 0.4714
    assert planning_blocks(s, 0.25, 0.05) == 44
    assert planning_blocks(0.35, 0.25, 0.05) == 25 and planning_blocks(0.60, 0.25, 0.05) == 71
    assert planning_blocks(s, 0.15, 0.05) == 175
    assert planning_blocks(s, 0.0, -0.05) == planning_blocks(s, 0.10, 0.05), "HINT: distance to the threshold."
    with pytest.raises(ValueError):
        planning_blocks(s, 0.05, 0.05)


@pytest.mark.parametrize("seed", [154, 1, 2])
def test_pass_rate_simulation_over_seeds(seed):
    s = 0.4714
    for g, want in ((10, 0.223), (44, 0.788), (46, 0.801)):
        assert simulate_pass_rate(g, 0.25, s, 0.05, seed=seed) == pytest.approx(want, abs=0.012), \
            "HINT: t quantile, G-1 degrees of freedom, ddof=1."
    for g in (10, 44):
        assert simulate_pass_rate(g, 0.05, s, 0.05, seed=seed) == pytest.approx(0.025, abs=0.005), \
            "HINT: at the threshold a pass is a false pass, about alpha/2 of the time."


@pytest.mark.parametrize("first_seed", [0, 10_000])
def test_coverage_on_clustered_data(first_seed):
    reps, hit_t, hit_row = 1500, 0, 0
    for seed in range(first_seed, first_seed + reps):
        d, blocks = simc.clustered(seed, blocks=10)
        _, lo, hi = t_interval(block_effects(d, blocks))
        hit_t += lo <= 0.25 <= hi
        _, lo, hi = t_interval(d)
        hit_row += lo <= 0.25 <= hi
    assert hit_t / reps == pytest.approx(0.95, abs=0.018), "HINT: block effects first, then the interval."
    assert 0.73 < hit_row / reps < 0.83, "HINT: rows treated as independent should undercover here."
