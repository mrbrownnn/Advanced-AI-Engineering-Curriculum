"""Guard signals and decisions: exact arithmetic from Lesson 6.6."""
import pytest
from hypothesis import given, settings, strategies as st

from guards import (Signals, Thresholds, avg_logprob, compression_ratio, needs_fallback, should_skip,
                    silence_guard)

T = Thresholds()
HTABLE = "HINT: walk this window through the decision table in Lesson 6.6."


def test_compression_ratio_worked_numbers():
    assert compression_ratio("Thank you. " * 30) == 13.75, "HINT: UTF-8 bytes over compressed bytes."
    assert compression_ratio("Thank you. " * 3) == 1.5
    assert compression_ratio("Thank you.") == pytest.approx(0.56, abs=0.005)
    assert compression_ratio("") == 0


def test_ratio_counts_bytes_not_characters():
    ascii_loop, accented = "ne" * 60, "né" * 60
    assert compression_ratio(accented) > 1.2 * compression_ratio(ascii_loop), \
        "HINT: é is two bytes in UTF-8."


def test_average_logprob_denominator():
    assert avg_logprob([-0.3, -2.5, -1.9, -0.2]) == pytest.approx(-0.98), \
        "HINT: the plain mean is -1.225 and would trigger a retry."
    assert avg_logprob([]) == 0


@pytest.mark.parametrize("signals,want", [
    ((13.75, -1.3, 0.7), (True, True)), ((13.75, -0.4, 0.7), (False, False)),
    ((13.75, -0.4, 0.1), (False, False)), ((0.56, -0.3, 0.8), (False, False)), ((2.6, -0.9, 0.65), (False, False))])
def test_decision_table(signals, want):
    s = Signals(*signals)
    assert (silence_guard(s, T), should_skip(s, T)) == want, f"{s}: {HTABLE}"
    assert needs_fallback(s, T) == (signals[0] > 2.4 or signals[1] < -1), f"{s}: {HTABLE}"


def test_comparisons_at_the_threshold():
    s = Signals(2.4, -1.0, 0.6)
    assert not needs_fallback(s, T) and not silence_guard(s, T) and not should_skip(s, T), \
        "HINT: a value equal to its threshold has not crossed it."
    edge = Signals(1.0, -1.0, 0.9)
    assert should_skip(edge, T) and not silence_guard(edge, T), \
        "HINT: the skip rule says 'not above -1', the silence guard says 'below -1'."


values = st.builds(Signals, st.floats(0, 20), st.floats(-5, 0), st.floats(0, 1))


@settings(max_examples=200, deadline=None)
@given(values, st.floats(-3, 0), st.floats(0, 1))
def test_a_cancelled_retry_is_always_skipped(s, logprob, no_speech):
    t = Thresholds(2.4, logprob, no_speech)
    if silence_guard(s, t):
        assert should_skip(s, t), f"{s}: HINT: Lesson 6.6 derives this implication."


def test_disabled_thresholds():
    s = Signals(13.75, -3.0, 0.99)
    off = Thresholds(None, None, None)
    assert not (needs_fallback(s, off) or silence_guard(s, off) or should_skip(s, off)), "HINT: None means off."
    assert should_skip(Signals(1, -0.1, 0.9), Thresholds(None, None, 0.6)), \
        "HINT: without a logprob threshold there is no exception to the skip."
    assert not silence_guard(s, Thresholds(2.4, None, 0.6)) and needs_fallback(s, Thresholds(2.4, None, None))
    assert needs_fallback(s, Thresholds(None, -1.0, None)) and not should_skip(s, Thresholds(2.4, -1.0, None))
