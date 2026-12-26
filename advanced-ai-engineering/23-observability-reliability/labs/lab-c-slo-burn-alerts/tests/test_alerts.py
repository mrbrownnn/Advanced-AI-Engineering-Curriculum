import math

import pytest

import alerts
import ledger
from alerts import Rule, evaluate
from faults import FAULT_START, Minute, simulate

README_LEDGER = dict(offered=120_000, rejected=6_000, ok=108_300, error=1_140, timeout=2_280,
                     cancelled=1_710, unfinished=570, good=104_000)


def test_readme_offered_views():
    v = ledger.sli_views(README_LEDGER)
    got = [v[k] * 100 for k in ("completion_conditioned", "admitted_completion", "offered_completion",
                                "offered_good", "good_excl_cancelled")]
    assert got == pytest.approx([98.96, 95.00, 90.25, 86.67, 87.92], abs=0.005), \
        "HINT: Lesson 23.3 lists the denominator of each view."
    assert v["bounds"] == pytest.approx((0.8667, 0.8714), abs=5e-5), "HINT: unknown outcomes could all go either way."
    with pytest.raises(ValueError):
        ledger.sli_views({**README_LEDGER, "unfinished": 0})


def test_readme_burn_arithmetic():
    assert [alerts.alert_burn(f, 720, w) for f, w in ((0.02, 1), (0.05, 6), (0.10, 72))] == pytest.approx([14.4, 6, 1])
    assert alerts.error_threshold(14.4, 0.99) == pytest.approx(0.144)
    assert alerts.error_threshold(alerts.alert_burn(0.02, 720, 1), 0.995) == pytest.approx(0.072)
    assert alerts.fire_time(0.99, 0.30, 60, 14.4) == pytest.approx(28.8), "HINT: Lesson 23.4 worked example."
    assert math.isinf(alerts.fire_time(0.99, 0.10, 60, 14.4))
    assert alerts.max_burn(0.90) == pytest.approx(10)
    with pytest.raises(ValueError):
        alerts.error_threshold(14.4, 0.90)
    assert 1 / (7200 * alerts.allowance(0.999)) == pytest.approx(0.139, abs=5e-4)


def steady(n_min, fault_at, ratio, per_min=1000):
    return [(int(per_min * ratio) if t >= fault_at else 0, per_min) for t in range(n_min)]


def test_fires_at_the_derived_time():
    f = evaluate(steady(300, 120, 0.30), Rule(60, 5, 14.4), 0.99)
    d = alerts.detection(f, 120, 300)
    assert d["delay_min"] == math.ceil(28.8), "HINT: windows end at the current minute and include it."
    assert d["false_minutes"] == 0


def test_short_window_resets_the_page():
    series = steady(200, 60, 0.50)[:120] + [(0, 1000)] * 80
    d = alerts.detection(evaluate(series, Rule(60, 5, 14.4), 0.99), 60, 120)
    assert d["detected"] and d["reset_min"] <= 5, "HINT: the short window asks: is it still happening?"


def test_long_window_ignores_a_blip():
    series = [(1000 if t == 100 else 0, 1000) for t in range(160)]
    assert not any(evaluate(series, Rule(60, 5, 14.4), 0.99)), "HINT: one bad minute is 1/60 of an hour."


def test_min_events_guards_low_traffic():
    series = [(1, 1) if t == 100 else (0, 0) for t in range(160)]
    assert any(evaluate(series, Rule(60, 5, 14.4), 0.999)), "HINT: one failure in one request is a 100% ratio."
    assert not any(evaluate(series, Rule(60, 5, 14.4, min_events=20), 0.999))


def test_bad_total_follows_the_declared_populations():
    m = Minute(offered=99, rejected=10, ok=50, slow=5, error=4, timeout=3, cancelled=2,
               exported=60, exported_error=6, exporter_dropped=4, labels=40, labels_bad=8)
    assert ledger.bad_total(m, "offered") == (24, 74), "HINT: rejections are offered requests too."
    assert ledger.bad_total(m, "span_success") == (6, 60)
    assert ledger.bad_total(m, "completeness") == (4, 64), "HINT: which admitted outcomes have no span?"
    assert ledger.bad_total(m, "quality") == (8, 40)
    with pytest.raises(ValueError):
        ledger.bad_total(m, "latency")


def first_fire(fault, sli):
    series = [ledger.bad_total(m, sli) for m in simulate(fault, seed=1)]
    return alerts.detection(evaluate(series, Rule(60, 5, 14.4), 0.99), FAULT_START, 600)


def test_each_fault_is_visible_in_the_right_sli():
    for fault in ("provider_error", "timeout", "rejection", "stall"):
        assert first_fire(fault, "offered")["detected"], f"HINT: {fault} changes offered outcomes."
    assert not first_fire("rejection", "span_success")["detected"], "HINT: rejected requests have no span."
    assert not first_fire("exporter_loss", "offered")["detected"]
    assert first_fire("exporter_loss", "completeness")["detected"]
    assert not first_fire("quality_regression", "offered")["detected"]
    assert first_fire("quality_regression", "quality")["delay_min"] > 60, "HINT: labels are late."


def test_budget_consumed_counts_bad_events_to_detection():
    series = steady(100, 50, 0.5, per_min=100)
    assert alerts.budget_consumed(series, 50, 10, 0.99, 1_000_000) == pytest.approx(500 / 10_000), \
        "HINT: the detection minute is included."
