"""BREAK: starter/bugged_load_report.py has one real bug. It passes once the bug is fixed in place."""
import bugged_load_report as bugged
from queuesim import poisson_arrivals, simulate

HINT = ("HINT: tabulate offered, timeout, p99_ms and within_slo for rates from idle to twice the capacity. "
        "Which column tells a different story from the others, and which requests is it missing?")


def test_tail_latency_agrees_with_the_other_columns():
    for rate in (60, 95, 150, 300):
        recs = simulate(poisson_arrivals(rate, 2000, seed=9), [10.0] * 2000, servers=1, timeout_ms=150)
        r = bugged.load_report(recs, [None] * 2000, slo_ms=150)
        slow_share = 1 - r["within_slo"]
        assert (r["p99_ms"] > 150) == (slow_share > 0.01), \
            f"at {rate}/s, {slow_share:.1%} of requests missed 150 ms but p99 is {r['p99_ms']:.0f} ms. {HINT}"
        assert (r["p50_ms"] > 150) == (slow_share > 0.5), \
            f"at {rate}/s, {slow_share:.1%} of requests missed 150 ms but p50 is {r['p50_ms']:.0f} ms. {HINT}"
