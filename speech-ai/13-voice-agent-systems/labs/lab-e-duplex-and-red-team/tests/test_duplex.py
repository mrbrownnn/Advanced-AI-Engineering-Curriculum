import numpy as np
import pytest
from duplex import PAD, FrameAssembler, RingContext, Talker, answer, apply_delays, theoretical_latency_ms

CODES = np.arange(1, 25).reshape(6, 4)
DELAYS = [0, 0, 1, 2]
FIX = ((0, 1000, "Rome"), (1500, 2000, "Milan"))


def test_delay_pattern():
    v = apply_delays(CODES, DELAYS)
    assert v.shape == (8, 4), "HINT: the last frame needs max(delays) more steps."
    assert v[0].tolist() == [1, 2, PAD, PAD] and v[2].tolist() == [9, 10, 7, 4], \
        "HINT: Lesson 13.6, Eq. 4. Step s holds the token of frame s - delay."
    assert v[-1].tolist() == [PAD, PAD, PAD, 24], "HINT: no token may be lost at the end."


@pytest.mark.parametrize("delays", [[0, 0, 0, 0], [0, 1, 1, 1], DELAYS])
def test_assembler_is_the_inverse(delays):
    a = FrameAssembler(delays)
    out = [a.step(row) for row in apply_delays(CODES, delays)]
    assert [f is None for f in out[:max(delays)]] == [True] * max(delays), \
        "HINT: LMGen.step returns None while delayed tokens are missing."
    np.testing.assert_array_equal(np.array(out[max(delays):]), CODES,
                                  err_msg="HINT: a frame is spread over several steps. Which step holds which token?")


def test_lesson_latency():
    assert [theoretical_latency_ms(80, [0] + [d] * 7) for d in (0, 1, 2)] == [80, 160, 240], \
        "HINT: Lesson 13.6: 80 ms per frame, plus 80 ms per step of delay."


def test_ring_equals_attention_over_the_last_steps():
    rng, ring, log = np.random.default_rng(0), RingContext(5, 8), []
    for i in range(13):
        k, v = rng.normal(size=8), rng.normal(size=8)
        ring.write(k, v)
        log = [*log, (k, v)][-5:]
        q = rng.normal(size=8)
        w = np.array([np.exp(20 * k @ q) for k, _ in log])
        want = sum(a * v for a, (_, v) in zip(w / w.sum(), log))
        np.testing.assert_allclose(ring.read(q), want, atol=1e-8,
                                   err_msg=f"HINT: after {i + 1} writes only the last 5 steps count, and empty slots never do.")


def test_fast_talker_uses_the_old_value():
    out = answer(FIX, Talker(160, 160, 80))
    assert (out.value, out.latency_ms) == ("Rome", 1320 - 2000), "HINT: it spoke 680 ms before the user was done."


def test_slow_pipeline_withdraws_in_time():
    out = answer(FIX, Talker(250, 840))
    assert (out.value, out.latency_ms, out.withdrawn) == ("Milan", 1090, 1), \
        "HINT: the decision at 1,250 ms was still silent when the user came back at 1,500."
    assert answer(FIX, Talker(600, 0)).withdrawn == 0, "HINT: no decision, nothing to withdraw."


def test_decisions_fall_on_frames():
    one = ((0, 1000, "Rome"),)
    assert answer(one, Talker(100, 160, 80)).latency_ms == 320, "HINT: 100 ms of silence is seen after two 80 ms frames."
    assert answer(one, Talker(160, 160, 80)).latency_ms == 320, "HINT: a whole number of frames is not rounded up."


def test_ties_go_to_the_user():
    out = answer(FIX, Talker(500, 0))
    assert (out.value, out.withdrawn) == ("Milan", 0), "HINT: speech at the moment of the decision: there is no decision."
    assert answer(FIX, Talker(200, 300)).withdrawn == 1, "HINT: speech at the moment of the first sample stops it."


def test_a_value_survives_speech_without_one():
    assert answer(((0, 500, "Rome"), (600, 900, None)), Talker(400, 0)).value == "Rome", \
        "HINT: 'please' does not delete the city."
