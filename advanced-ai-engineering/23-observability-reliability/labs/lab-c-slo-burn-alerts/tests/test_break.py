"""Stays red until starter/bugged_alerts.py is fixed."""
import bugged_alerts
from bugged_alerts import Rule, evaluate


def test_alert_agrees_with_a_recount_of_the_events():
    # Uneven traffic: one busy healthy minute in five, then a trickle with some failures.
    series = [(0, 2000) if t % 5 == 0 else (1, 3) for t in range(240)]
    rule = Rule(60, 5, 14.4)
    bad = sum(b for b, _ in series[-60:])
    total = sum(t for _, t in series[-60:])
    assert bad / total < 0.144
    assert not evaluate(series, rule, 0.99)[-1], \
        "HINT: recount bad and total events in the window yourself and compare with what the alert used."


def test_a_real_outage_in_a_busy_minute_still_pages():
    series = [(1500, 2000) if t % 5 == 0 else (0, 3) for t in range(240)]
    assert bugged_alerts.evaluate(series, Rule(60, 5, 14.4), 0.99)[-1], \
        "HINT: most requests are failing. Does the alert agree?"
