import pytest
from debounce import Segment, VadParams, pauses, segments
from endpointing import (DynamicDelay, effective_tau, p_cut, predicted_cut_rate, run_endpointer,
                         smallest_tau, survival)

TEN = [120, 180, 250, 300, 340, 420, 480, 610, 750, 900]
YES, NO = (0.9, 0.8), (0.1, 0.2)


def test_lesson_worked_example():
    assert survival(TEN, 500) == 0.3 and survival(TEN, 610) == 0.3, "HINT: a pause equal to tau fires."
    assert survival([], 500) == 0.0, "HINT: no pauses, no cut-off."
    assert p_cut(0.3, 2) == pytest.approx(0.51) and p_cut(0.02, 10) == pytest.approx(0.183, abs=5e-4), \
        "HINT: the turn survives only if every pause is short."
    assert smallest_tau(TEN, [1000, 500, 800, 650], 2, 0.2) == 800, "HINT: Guided Practice (a) of Lesson 13.2."
    assert smallest_tau(TEN, [500, 650], 2, 0.2) is None, "HINT: no candidate is good enough."


def test_prediction_uses_each_turns_own_count():
    assert predicted_cut_rate(TEN, [0, 2, 0, 2], 500) == pytest.approx(0.255), \
        "HINT: average P_cut over turns. Do not put the average count into P_cut."


def test_dynamic_delay_worked_example():
    policy = DynamicDelay(500, 3000)
    assert [round(policy.observe(1200), 1) for _ in range(3)] == [570, 633, 689.7], "HINT: Lesson 13.2, example 2."
    assert policy.observe(4000) == pytest.approx(689.7), "HINT: pauses above the maximum are not learned."
    for _ in range(200):
        policy.observe(50)
    assert policy.delay == 500, "HINT: the clip keeps the configured minimum."


def seg(start, end):
    return Segment(start, end, start + 192, end + 192)


def test_endpoint_waits_for_debounce_plus_delay():
    out = run_endpointer([seg(0, 1000)], [500], 1000)
    assert out.t_eot == 692 and not out.cut, "HINT: the delay starts when the VAD declares QUIET."


@pytest.mark.parametrize("gap, alarms", [(499, 0), (500, 1), (900, 1)])
def test_the_vad_must_notice_that_the_user_is_back(gap, alarms):
    segs = [seg(0, 1000), seg(1000 + gap, 3000)]
    out = run_endpointer(segs, [500, 500], 3000)
    assert (out.false_alarms, out.t_eot) == (alarms, 692), \
        "HINT: compare the fire time with speaking_at of the next segment. A tie fires."


def test_several_alarms_and_speech_after_the_end():
    segs = [seg(0, 1000), seg(2000, 3000), seg(4000, 5000), seg(5100, 5400), seg(9000, 9500)]
    out = run_endpointer(segs, [300] * 5, 5000)
    assert out.false_alarms == 2 and out.t_eot == 5400 + 192 + 300 - 5000, \
        "HINT: background speech delays the real endpoint, but it is not a cut-off, and only the first fire counts."


def test_undetected_ending():
    out = run_endpointer([seg(0, 1000)], [300], 5000)
    assert out.false_alarms == 1 and out.t_eot is None, "HINT: the VAD missed the last words: there is no endpoint."


@pytest.mark.parametrize("start, stop", [(0.2, 0.2), (0.1, 0.4), (0.4, 0.1)])
def test_effective_tau_is_the_real_boundary(start, stop):
    p, delay = VadParams(start_secs=start, stop_secs=stop), 480
    tau = effective_tau(delay, p)
    for gap, fires in ((tau - 32, 0), (tau, 1)):
        segs = segments([YES] * 20 + [NO] * int(gap // 32) + [YES] * 20 + [NO] * 20, p)
        assert pauses(segs) == [gap]
        assert run_endpointer(segs, [delay] * 2, segs[-1].end).false_alarms == fires, \
            f"HINT: with {p}, a pause of {gap} ms contradicts your effective tau of {tau} ms."
