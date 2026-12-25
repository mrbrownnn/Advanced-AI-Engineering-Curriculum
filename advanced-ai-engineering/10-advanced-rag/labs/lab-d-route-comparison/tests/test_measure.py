"""Lab D: matched comparisons and honest denominators."""
import math

import pytest
from measure import check_matched, paired_difference, slo_goodput, summarize
from service import Record, arrivals, make_questions, run_route


def rec(i=0, correct=True, latency=1.0, cost=0.01, stale=False, bad=0, late=False):
    return Record(i, "lookup", "rag", correct, stale, bad, latency, cost, late)


def test_check_matched():
    base = {"snapshot": 102, "eligible": "e1", "questions": "q", "reader": "r", "arrivals": "a"}
    check_matched({"rag": base, "lc": dict(base)})
    with pytest.raises(ValueError, match="eligible.*snapshot|snapshot.*eligible"):
        check_matched({"rag": base, "lc": {**base, "snapshot": 101, "eligible": "e2"}})
    with pytest.raises(ValueError, match="reader"):
        check_matched({"rag": base, "lc": {k: v for k, v in base.items() if k != "reader"}})
    with pytest.raises(ValueError, match="reader"):
        check_matched({"lc": {k: v for k, v in base.items() if k != "reader"}, "rag": base})


def test_summary_counts_failures():
    rows = [rec(i) for i in range(8)] + [rec(8, False, 20.0, 0.03, late=True), rec(9, False, 2.0, stale=True, bad=2)]
    m = summarize(rows)
    h = "HINT: every request that arrived belongs in the denominator."
    assert (m.quality, m.stale_rate, m.access_violations) == (0.8, 0.1, 1), h
    assert m.cost_usd == pytest.approx(0.012), "HINT: failed work was still paid for."
    assert m.p95_s == 20.0, "HINT: a timeout is a latency of at least the timeout, not a missing value."
    with pytest.raises(ValueError):
        summarize([])


@pytest.mark.parametrize("n,want", [(20, 19), (100, 95), (101, 96), (1, 1)])
def test_p95_nearest_rank(n, want):
    assert summarize([rec(latency=float(i)) for i in range(n, 0, -1)]).p95_s == want, "HINT: ceil(0.95 n), 1-based."


def test_goodput_needs_every_condition():
    rows = [rec(), rec(latency=4.0), rec(latency=4.1), rec(correct=False), rec(stale=True), rec(bad=1)]
    assert slo_goodput(rows, 4.0, 2.0) == 1.0, "HINT: two of these six answers are good; divide by the duration."


def test_paired_difference():
    a, b = [True, True, False, False], [True, False, True, True]
    mean, se = paired_difference(a, b)
    assert mean == pytest.approx(0.25), "HINT: b minus a."
    assert se == pytest.approx(math.sqrt((0.75 ** 2 * 2 + 0.25 ** 2 + 1.25 ** 2) / 3 / 4)), "HINT: spread of differences."
    assert paired_difference(a, a) == (0.0, 0.0), "HINT: identical routes have no uncertainty in their difference."
    with pytest.raises(ValueError):
        paired_difference(a, b[:3])


def test_overload_shows_up_in_your_metrics():
    qs = make_questions(50)
    calm, busy = (summarize(run_route("long_context", qs, arrivals(len(qs), qps))) for qps in (0.5, 20.0))
    assert busy.p95_s > 3 * calm.p95_s and busy.quality < calm.quality, \
        "HINT: an overloaded route must look worse in both latency and quality."
