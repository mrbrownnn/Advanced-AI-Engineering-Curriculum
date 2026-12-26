"""BREAK: starter/bugged_link_report.py runs and prints reasonable numbers. It is wrong.

This test does not need your other files.
"""
import numpy as np
import pytest

from bugged_link_report import Finished, link_report

HINT = "HINT: count the bytes that left the uplink in one second and compare them with its bandwidth."


def pool(replicas, rate, seed=0, n=300, size=2.6e9):
    rng = np.random.default_rng(seed)
    ends = np.cumsum(rng.exponential(1 / rate, n))
    return [Finished(i, i % replicas, float(t), size * float(rng.uniform(0.5, 1.5))) for i, t in enumerate(ends)]


def test_uplink_never_exceeds_its_bandwidth():
    for replicas in (1, 4):
        for rate in (1.0, 3.0, 6.0):
            jobs = pool(replicas, rate)
            rows = {rid: (a, b) for rid, a, b in link_report(jobs, 10e9)["rows"]}
            assert len(rows) == len(jobs)
            for t in np.arange(0.0, max(b for _, b in rows.values()), 1.0):
                sent = sum(10e9 * max(0.0, min(b, t + 1) - max(a, t)) for a, b in rows.values())
                assert sent <= 10e9 * (1 + 1e-9), f"{replicas} replicas, {rate}/s: {sent / 1e9:.1f} GB in one second. {HINT}"


def test_report_does_not_depend_on_who_sends():
    one, four = link_report(pool(1, 3.0), 10e9), link_report(pool(4, 3.0), 10e9)
    assert one["mean_tail_s"] == pytest.approx(four["mean_tail_s"]), "HINT: the same bytes at the same times cross the same uplink."
    assert one["busy"] == pytest.approx(four["busy"])


def test_busy_share_is_consistent_with_the_rows():
    jobs = pool(4, 6.0)
    r = link_report(jobs, 10e9)
    span = max(b for _, _, b in r["rows"]) - min(a for _, a, _ in r["rows"])
    assert r["busy"] == pytest.approx(sum(j.size for j in jobs) / 10e9 / span), "HINT: busy = bytes / bandwidth / time, for one uplink."
    assert r["busy"] > 0.98, f"HINT: this pool offers 1.5 times what the uplink can carry, yet busy is {r['busy']:.2f}."


def test_quiet_uplink():
    r = link_report([Finished(0, 0, 0.0, 1e9), Finished(1, 1, 5.0, 1e9)], 10e9)
    assert r["mean_tail_s"] == pytest.approx(0.105) and r["rows"][1][1] == 5.0
