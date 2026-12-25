import pytest

import align
import streams


def test_lesson_worked_example():
    a = align.to_reference(1_048_000, (1_000_000, 100.000), 48_000)
    v = align.to_reference(5_088_200, (5_000_000, 100.020), 90_000)
    assert a == pytest.approx(101.0) and v == pytest.approx(101.0), "HINT: ticks / rate + report time."
    assert align.skew_ms(v, a) == pytest.approx(0.0, abs=1e-6), "HINT: arrival times are not sampling times."


def test_guided_practice_sign_and_window():
    a = align.to_reference(32_000, (0, 50.000), 16_000)
    v = align.to_reference(180_900, (0, 50.010), 90_000)
    assert align.skew_ms(v, a) == pytest.approx(20.0), "HINT: video minus audio."
    assert align.window_index(a, 50.0, 2.0) == 1 and align.window_index(v, 50.0, 2.0) == 1, \
        "HINT: [50, 52) does not contain 52."
    assert align.window_index(49.9, 50.0, 2.0) == -1, "HINT: floor, also below the origin."


def test_wrap_both_directions():
    assert align.tick_delta(100, 2**32 - 100) == 200, "HINT: forward across the wrap."
    assert align.tick_delta(2**32 - 100, 100) == -200, "HINT: an item older than the report."
    assert align.tick_delta(500, 1000) == -500, "HINT: deltas are signed."


@pytest.mark.parametrize("wrap", [False, True])
def test_mapping_recovers_sampling_time(wrap):
    s = streams.make_streams(wrap=wrap, seed=4)
    for it in s["items"]:
        sr = s["sender_reports"][it["stream"]][0]
        got = align.to_reference(it["rtp"], sr, s["rates"][it["stream"]])
        assert got == pytest.approx(it["true_s"], abs=1e-4), "HINT: check wrap and the per-stream rate."


def test_rate_estimate_sees_drift():
    s = streams.make_streams(video_rate_error=0.01, wrap=True)
    r1, r2, r3 = s["sender_reports"]["video"]
    assert align.estimate_rate(r2, r3) == pytest.approx(90_900, rel=1e-4), "HINT: ticks over reference time."
    assert align.estimate_rate(r1, r2) < 90_400, "HINT: the clock changed at the midpoint."
    with pytest.raises(ValueError):
        align.estimate_rate(r2, r2)


def test_window_waits():
    items = [{"stream": "audio", "t_ref": 0.5, "arrival_s": 0.6},
             {"stream": "video", "t_ref": 1.9, "arrival_s": 2.4},
             {"stream": "audio", "t_ref": 2.5, "arrival_s": 2.6}]
    w = align.window_waits(items, 0.0, 2.0, lookahead_s=0.1)
    assert w[0]["last_stream"] == "video" and w[0]["wait_s"] == pytest.approx(0.5), \
        "HINT: lookahead plus the slowest stream's lag."
    assert w[1]["emit_s"] == pytest.approx(4.1), "HINT: a window cannot close before it ends."
