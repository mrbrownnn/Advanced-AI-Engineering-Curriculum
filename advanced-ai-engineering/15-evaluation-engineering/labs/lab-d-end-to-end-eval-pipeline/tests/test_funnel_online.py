import collections

import numpy as np
import pytest

from funnel import stage_report
from online import arm_difference, assign, mixed_exposure, rollout_decision, srm_p_value


def test_lesson_stage_table():
    ids = [f"d{i}" for i in range(9)]
    slice_suite = {"d0", "d1", "d2", "d6", "d7"}
    audit = {"d0", "d1", "d2", "d8"}
    contract = {"d0", "d1", "d2", "d3", "d4", "d5"}
    # as in the lesson, everything the contract checks find is also found downstream
    slice_suite, audit = slice_suite | {"d3", "d4", "d5"}, audit | {"d3"}
    stages = [{"name": "contract", "cost": 2, "blocks": contract},
              {"name": "slice", "cost": 40, "blocks": slice_suite | {"ok1"}},
              {"name": "audit", "cost": 120, "blocks": audit}]
    defects = {d: "minor" for d in ids + ["lost"]}
    defects.update(d6="severe", d7="severe")
    r = stage_report(stages, defects, {"ok1", "ok2"})
    s = r["stages"]
    assert (s["contract"]["unique"], s["contract"]["cost_per_unique"]) == (0, None)
    assert (s["slice"]["unique"], s["slice"]["severe_unique"], s["slice"]["cost_per_unique"]) == (2, 2, 20), \
        "HINT: unique means no other stage blocked it."
    assert (s["audit"]["unique"], s["audit"]["cost_per_unique"]) == (1, 120)
    assert s["slice"]["false_blocks"] == 1 and s["contract"]["false_blocks"] == 0
    assert r["escaped"] == ["lost"]
    assert (r["cost_to_detect"]["d0"], r["cost_to_detect"]["d6"], r["cost_to_detect"]["d8"]) == (2, 42, 162), \
        "HINT: you pay for every stage up to the one that catches it."


def test_assignment():
    arms = [assign(f"u{i}", "s1") for i in range(4000)]
    assert 0.47 < arms.count("A") / 4000 < 0.53
    assert arms == [assign(f"u{i}", "s1") for i in range(4000)]
    assert arms != [assign(f"u{i}", "s2") for i in range(4000)], "HINT: the salt separates experiments."
    assert assign("u0", "s1") == arms[0]
    assert collections.Counter(arms).keys() == {"A", "B"}
    assert mixed_exposure([("u1", "A"), ("u1", "A"), ("u2", "A"), ("u2", "B")]) == 0.5


def test_assignment_is_stable_across_processes():
    import os
    import pathlib
    import subprocess
    import sys

    import online
    code = "from online import assign; print(''.join(assign(f'u{i}', 'x') for i in range(64)))"
    path = str(pathlib.Path(online.__file__).parent)
    out = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONPATH": path, "PYTHONHASHSEED": seed,
                               "PYTHONDONTWRITEBYTECODE": "1"}).stdout for seed in ("1", "2")}
    assert len(out) == 1, "HINT: the same user must keep the same arm after a restart."


def test_srm():
    assert srm_p_value(500, 500) == pytest.approx(1.0)
    assert srm_p_value(560, 440) < 0.001 < srm_p_value(520, 480)
    assert srm_p_value(900, 100, share_a=0.9) == pytest.approx(1.0), "HINT: the designed share is not always half."
    false_alarms = np.mean([srm_p_value(n, 1000 - n) < 0.001
                            for n in np.random.default_rng(0).binomial(1000, 0.5, 5000)])
    assert false_alarms < 0.004


def test_welch_interval_value():
    # arm a: n=8, small spread; arm b: n=4, large spread
    a, b = [0, 1, 0, 1, 0, 1, 0, 1], [-4, 6, -2, 8]
    diff, lo, hi = arm_difference(a, b)
    assert diff == pytest.approx(1.5)
    assert (lo, hi) == pytest.approx((-7.845, 10.845), abs=0.01), \
        "HINT: the degrees of freedom depend on which arm carries the variance."


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_welch_coverage(seed):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(2000):
        _, lo, hi = arm_difference(rng.normal(0, 1, 60), rng.normal(0.5, 3, 20))
        hits += lo <= 0.5 <= hi
    assert hits / 2000 == pytest.approx(0.95, abs=0.016), "HINT: unequal sizes and variances; use Welch."


def test_rollout():
    d = rollout_decision
    assert d("RELEASE", (0.0, 0.1), 0.5, 0, 0.02) == "PROMOTE"
    assert d("RELEASE", (-0.1, 0.1), 0.5, 0, 0.02) == "HOLD"
    assert d("RELEASE", (-0.2, -0.05), 0.5, 0, 0.02) == "ROLLBACK", "HINT: offline evidence does not outvote users."
    assert d("HOLD", (0.0, 0.1), 0.5, 0, 0.02) == "HOLD"
    assert d("RELEASE", (0.0, 0.1), 1e-6, 0, 0.02) == "INVALID", "HINT: broken assignment, unreadable result."
    assert d("RELEASE", (0.0, 0.1), 1e-6, 1, 0.02) == "ROLLBACK"
    assert d("RELEASE", (-0.2, -0.05), 1e-6, 0, 0.02) == "INVALID", "HINT: which rule comes first?"
