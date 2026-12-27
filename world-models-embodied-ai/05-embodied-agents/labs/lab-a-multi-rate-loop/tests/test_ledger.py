import math

import pytest

from ledger import fit_line, summarize
from world import Command


def cmds(spec):
    return [Command(s, 0.0 if s in ("run", "hold") else None, a, 0) for s, a in spec]


def test_summary_by_hand():
    c = cmds([("none", math.inf), ("run", 0.1), ("run", 0.2), ("hold", 0.3), ("stop", 0.9), ("stop", 1.0),
              ("run", 0.2), ("stop", 0.8)])
    s = summarize(c, [0.3, -0.4], action_hz=10)
    assert s["age_mean_s"] == pytest.approx(0.2), "HINT: a stopped robot is not moving on an old command."
    assert s["age_max_s"] == pytest.approx(0.3)
    assert s["age_p99_s"] == pytest.approx(0.297), "HINT: linear interpolation between ordered values."
    assert s["gap_s"] == pytest.approx(0.2), "HINT: holding is also a period without a new command."
    assert s["stopped_s"] == pytest.approx(0.3)
    assert s["watchdog_stops"] == 2, "HINT: count entries into the stop state."
    assert s["rms_error_m"] == pytest.approx(math.sqrt(0.125)), "HINT: errors of opposite sign must not cancel."


def test_all_stopped_has_no_age():
    s = summarize(cmds([("stop", 2.0)]), [0.0], 10)
    assert math.isnan(s["age_max_s"]) and s["watchdog_stops"] == 1, "HINT: nothing moved, so there is no age to report."


def test_fit_line():
    assert fit_line([0, 1, 2], [1, 3, 5]) == pytest.approx((2, 1, 1))
    slope, _, r2 = fit_line([0, 1, 2, 3], [0, 1, 1, 0])
    assert slope == pytest.approx(0) and r2 == pytest.approx(0), "HINT: a line explains nothing here."
