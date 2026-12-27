import numpy as np
import pytest
from aec import EchoCanceller
from scene import RATE, Room, make_reply


def echo_of(ref, gain=0.6):
    return np.convolve(ref, Room(gain).response())[:len(ref)]


def level_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-12)


@pytest.fixture(scope="module")
def reference():
    rng = np.random.default_rng(0)
    return np.concatenate([make_reply(rng).audio for _ in range(2)])[:RATE * 6]


def test_first_block_is_untouched_by_a_filter_that_knows_nothing():
    rng = np.random.default_rng(1)
    ref, mic = rng.normal(size=32), rng.normal(size=32)
    out = EchoCanceller().process(ref, mic)
    np.testing.assert_allclose(out, mic, err_msg="HINT: the output uses the weights from before the update.")


def test_echo_is_removed_after_learning(reference):
    mic = echo_of(reference) + np.random.default_rng(2).normal(0, 1e-3, len(reference))
    out = EchoCanceller().process(reference, mic)
    drop = level_db(mic[-2 * RATE:]) - level_db(out[-2 * RATE:])
    assert drop > 20, f"HINT: the echo fell by only {drop:.1f} dB. Row i of X holds the taps reference samples that end at sample i."


def test_state_carries_over_between_frames(reference):
    ref, mic = reference[:RATE * 2], echo_of(reference)[:RATE * 2]
    whole, split = EchoCanceller(), EchoCanceller()
    a = whole.process(ref, mic)
    b = np.concatenate([split.process(ref[i:i + 160], mic[i:i + 160]) for i in range(0, len(ref), 160)])
    np.testing.assert_allclose(a, b, atol=1e-9, err_msg="HINT: keep the last taps - 1 reference samples between calls.")


def test_silent_reference_teaches_nothing():
    c = EchoCanceller(double_talk_ratio=None)
    mic = np.random.default_rng(3).normal(size=320)
    np.testing.assert_allclose(c.process(np.zeros(320), mic), mic)
    assert not c.w.any(), "HINT: with no playback there is no echo to learn from."


def test_double_talk_freezes_the_filter_and_keeps_the_user(reference):
    c, echo = EchoCanceller(), echo_of(reference)
    half = RATE * 3
    c.process(reference[:half], echo[:half])
    before = c.w.copy()
    user = 2.0 * np.random.default_rng(4).choice([-1, 1], size=half)   # louder than any reference sample
    out = c.process(reference[half:], echo[half:] + user)
    np.testing.assert_array_equal(c.w, before, err_msg="HINT: loud near-end sound is not echo. Do not learn from it.")
    assert level_db(out - user) < level_db(echo[half:]) - 15, "HINT: subtract the echo during double talk too."


def test_geigel_rule_looks_at_history():
    c = EchoCanceller()
    loud_then_quiet = np.concatenate([np.ones(100), np.zeros(187)])
    assert c.adapt(loud_then_quiet, np.full(32, 0.5)), "HINT: compare with the loudest sample of ALL the reference given."
    assert not c.adapt(loud_then_quiet, np.full(32, -1.5)), "HINT: use absolute values."
    assert EchoCanceller(double_talk_ratio=None).adapt(loud_then_quiet, np.full(32, 9.0)), \
        "HINT: None switches the double-talk rule off."
