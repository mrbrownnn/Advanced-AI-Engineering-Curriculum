import json
import pathlib

import pytest
from hypothesis import given, strategies as st

from bugged_report import step_report
from overlap import bucket_table, compute_slowdown, hidden_time, serial_channel, union
from tracegen import build

FIX = pathlib.Path(__file__).resolve().parents[1] / "fixtures"
HUNION = "HINT: Lesson 26.4: concurrent intervals must be unioned. A moment counts once."
HREADY = "HINT: which gradient of the bucket arrives last?"
spans = st.lists(st.tuples(st.integers(0, 30), st.integers(1, 10)).map(lambda t: (t[0], t[0] + t[1])), max_size=8)


def test_worked_example_26_4():
    small = serial_channel([30, 55, 80, 110], [25] * 4)
    assert small == [(30, 55), (55, 80), (80, 105), (110, 135)], "HINT: wait for the bucket and for the channel."
    large = serial_channel([55, 110], [42] * 2)
    compute = [(0, 120)]
    exposed = [sum(b - a for a, b in c) - hidden_time(c, compute) for c in (small, large)]
    assert exposed == [15, 32], "HINT: what is left of the collective after compute ends?"


def test_channel_is_busy_and_order_is_by_readiness():
    assert serial_channel([10, 0, 12], [20, 5, 1]) == [(10, 30), (0, 5), (30, 31)], \
        "HINT: the channel serves in order of readiness, but you return the input order."


@given(spans, spans)
def test_union_and_hidden_time_count_moments(a, b):
    u = union(a)
    assert all(x[1] < y[0] for x, y in zip(u, u[1:])), HUNION
    on = [[any(s <= t < e for s, e in x) for t in range(45)] for x in (a, b)]
    assert sum(e - s for s, e in u) == sum(on[0]), HUNION
    assert hidden_time(a, b) == sum(x and y for x, y in zip(*on)), HUNION


def test_bucket_table_on_the_fixture():
    events = json.loads((FIX / "step.trace.json").read_text())["traceEvents"]
    rows = bucket_table(events)
    assert [r["bucket"] for r in rows] == [0, 1, 2, 3], "HINT: one row per bucket, sorted."
    assert rows[0]["ready"] == pytest.approx(30), f"{HREADY} Check the units too."
    assert all(r["ready"] <= r["start"] + 1e-6 for r in rows), HREADY
    step = max(e["ts"] + e["dur"] for e in events) / 1000
    assert rows[-1]["end"] == pytest.approx(step), "HINT: the last bucket gates the optimizer here."


def test_bucket_table_waits_for_the_last_gradient_and_the_channel():
    def ev(cat, ts, dur, **args):
        return {"cat": cat, "name": f"{cat}{ts}", "ts": ts * 1000, "dur": dur * 1000, "args": args}

    rows = bucket_table([ev("collective", 30, 10, bucket=1), ev("compute", 0, 5, grad_bucket=1),
                         ev("compute", 6, 6, grad_bucket=0), ev("compute", 12, 10, grad_bucket=1),
                         ev("compute", 12, 13), ev("collective", 12, 18, bucket=0), ev("compute", 33, 2)])
    keys = ("bucket", "ready", "start", "end", "queued", "exposed")
    assert [tuple(r[k] for k in keys) for r in rows] == [(0, 12, 12, 30, 0, 5), (1, 22, 30, 40, 8, 8)], \
        f"{HREADY} {HUNION}"


def test_slowdown_compares_the_same_kernels():
    plan = [[7, 6, 5, 4], [3, 2, 1, 0]]
    quiet = build(plan, collectives=False)
    assert compute_slowdown(build(plan, contention=1.0), quiet) == pytest.approx(1), "HINT: compare durations."
    assert 1.02 < compute_slowdown(build(plan, contention=1.2), quiet) < 1.2, \
        "HINT: only the kernels that run beside a collective get slower."


def _trace(compute, comm):
    return [{"cat": c, "name": str(i), "ts": a * 1000, "dur": (b - a) * 1000, "args": {}}
            for c, x in (("compute", compute), ("collective", comm)) for i, (a, b) in enumerate(x)]


@given(spans.filter(bool), spans.filter(bool))
def test_report_agrees_with_a_clock(compute, comm):
    """BREAK: sample every millisecond and count. The report must give the same overlap."""
    comm = [(100 * i + a, 100 * i + b) for i, (a, b) in enumerate(comm)]       # one collective at a time
    compute = [(100 * i + a, 100 * i + b) for i in range(len(comm)) for a, b in compute]
    want = sum(any(a <= t < b for a, b in comm) and any(a <= t < b for a, b in compute)
               for t in range(100 * len(comm)))
    got = step_report(_trace(compute, comm))
    assert got["overlap_ms"] == pytest.approx(want), \
        f"compute {compute}, collectives {comm}. HINT: compare the report with a trace small enough to check by eye."
    assert got["comm_ms"] == pytest.approx(sum(b - a for a, b in comm)), "HINT: this number was right. Keep it."
