import numpy as np
import pytest

import simc
from bugged_slice_report import slice_report


def test_report_on_the_complete_table():
    out = slice_report(simc.load("p15"), ["T1", "T4"])
    assert (out["T4"]["low"], out["T4"]["high"]) == pytest.approx((-0.911, -0.256), abs=1e-3)
    assert out["T4"]["state"] == "refuted"


def test_unrelated_users_do_not_change_a_slice():
    rows = simc.load("p15")
    extra = rows + [{"block": f"N{i}", "item": "T1", "slice": "T1", "a": 1, "b": 1} for i in range(36)]
    before, after = slice_report(rows, ["T4"])["T4"], slice_report(extra, ["T4"])["T4"]
    for key in ("mean", "low", "high", "blocks"):
        assert after[key] == pytest.approx(before[key]), (
            "HINT: these users never ran T4. Check what the report believes its sample size is.")


def test_false_pass_rate_at_the_margin():
    """True T4 effect exactly -tau: a 95% gate should pass about 2.5% of the time."""
    rng = np.random.default_rng(0)
    passes, reps = 0, 600
    for _ in range(reps):
        rows = [{"block": u, "item": "T1", "slice": "T1", "a": 0, "b": 0} for u in range(100)]
        rows += [{"block": u, "item": "T4", "slice": "T4", "a": 0.0, "b": float(rng.normal(-0.2, 0.6))}
                 for u in range(20)]
        passes += slice_report(rows, ["T1", "T4"], tau=0.2)["T4"]["state"] == "pass"
    assert passes / reps < 0.05, f"HINT: false-pass rate {passes / reps}. Which observations are real?"
