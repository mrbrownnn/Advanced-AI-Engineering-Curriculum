import pytest
from loop import EVENTS, Trace
from waterfall import STAGES, percentile, rank_savings, stage_ms, summarize, turn_ms


def trace(i, durations, cut=False):
    now, t = 1000.0, {"user_end": 1000.0}
    for event, d in zip(EVENTS[1:], durations):
        now += d
        t[event] = now
    return Trace(i, {k: t[k] for k in EVENTS[:3]} if cut else t, cut)


BASE = [40, 500, 100, 350, 200, 150, 40, 60]


def test_stages_add_up_to_the_turn():
    d = stage_ms(trace(0, BASE))
    assert list(d) == list(STAGES) and list(d.values()) == BASE, "HINT: each stage ends where the next one starts."
    assert turn_ms(trace(0, BASE)) == 1440, "HINT: from user_end to played."


def test_nearest_rank():
    assert percentile([30, 10, 20, 40], 0.5) == 20, "HINT: at least half of the values are at or below 20."
    assert percentile(list(range(1, 101)), 0.95) == 95, "HINT: rank = ceil(q * n)."
    assert percentile([7], 0.95) == 7, "HINT: one value is every percentile."


def test_turn_percentile_is_measured_not_summed():
    """Two stages that are slow in different turns: neither tail is in the other's turn."""
    rows = []
    for i in range(100):
        d = list(BASE)
        d[1] += 1000 * (i < 6)
        d[3] += 1000 * (i >= 94)
        rows.append(trace(i, d))
    s = summarize(rows)
    assert s["turn_p95"] == 2440 and s["sum_stage_p95"] == 3440, \
        "HINT: take the percentile of per-turn latency. The p95 of a sum is not the sum of p95s."


def test_cut_turns_are_counted_but_not_timed():
    s = summarize([trace(0, BASE), trace(1, BASE), trace(2, BASE, cut=True)])
    assert (s["n"], s["cut"], s["turn_p50"]) == (3, 1, 1440), \
        "HINT: a cut turn has no latency. Report how many there were."
    assert sum(s["share_p50"].values()) == pytest.approx(1), "HINT: shares of the sum of medians."
    assert s["share_p50"]["eot"] == pytest.approx(0.347, abs=5e-4), "HINT: 500 / 1,440."


def test_rank_savings_caps_at_the_stage():
    ranked = rank_savings([trace(i, BASE) for i in range(5)], {"asr": 400, "ttft": 150, "eot": 250})
    assert ranked == [("eot", 250), ("ttft", 150), ("asr", 100)], \
        "HINT: a stage that takes 100 ms cannot give back 400 ms."
