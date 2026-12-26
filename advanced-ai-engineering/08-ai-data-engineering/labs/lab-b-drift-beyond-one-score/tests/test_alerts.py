"""Lab B: alert economics (Lesson 8.3, Worked Example 3)."""
import pytest

import alerts as A

TABLE = [(40, 4, 4800, 3000), (8, 3, 960, 6000), (3, 2, 360, 9000)]


@pytest.mark.parametrize("alerts,flagged,inv,missed", TABLE)
def test_lesson_costs(alerts, flagged, inv, missed):
    c = A.alert_cost(alerts, flagged, 5, 1.5, 80, 3000)
    assert (c["investigation"], c["missed"], c["total"]) == (inv, missed, inv + missed), "HINT: 120 per alert, 3000 per miss."


def test_doubling_miss_cost_reorders_the_rules():
    totals = [A.alert_cost(a, k, 5, 1.5, 80, 6000)["total"] for a, k, *_ in TABLE]
    assert totals == [10800, 12960, 18360], "HINT: only the missed term doubles."


def test_cooldown():
    assert A.open_alerts([1, 1, 1, 1, 1, 0, 0, 1], 3) == [0, 3, 7], "HINT: a rule that stays on keeps costing money."
    assert A.open_alerts([0, 1, 0, 1, 1], 3) == [1, 4], "HINT: cooldown counts from the day the alert opened."
    assert A.open_alerts([False] * 5, 3) == [], "HINT: no flag, no alert."


def test_scoring():
    s = A.score_alerts([2, 11, 13, 30, 55], [(10, 19), (28, 29), (40, 49)], grace=1)
    assert (s["alerts"], s["false_alerts"], s["flagged"], s["incidents"]) == (5, 2, 2, 3), \
        "HINT: days 11 and 13 hit the same incident; day 30 is inside the grace period."
    assert s["precision"] == pytest.approx(3 / 5), "HINT: precision counts alerts."
    assert s["recall"] == pytest.approx(2 / 3), "HINT: recall counts incidents."
    assert s["mean_delay"] == pytest.approx((1 + 2) / 2), "HINT: first alert day minus start, flagged incidents only."


def test_scoring_boundaries():
    assert A.score_alerts([5, 9], [(5, 9)])["false_alerts"] == 0, "HINT: both ends are inside the incident."
    assert A.score_alerts([4], [(5, 9)], grace=3)["false_alerts"] == 1, "HINT: grace extends the end, not the start."
    s = A.score_alerts([], [(1, 2)])
    assert (s["precision"], s["recall"], s["mean_delay"]) == (None, 0, None), "HINT: no alerts means precision is undefined, not 0 or 1."
    assert A.score_alerts([3], [])["recall"] is None, "HINT: no incidents means recall is undefined."
