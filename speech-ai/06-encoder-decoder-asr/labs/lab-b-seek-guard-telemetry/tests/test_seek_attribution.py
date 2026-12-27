"""The seek rule, and error attribution by time."""
import pytest

from attribution import insertion_rate_by_no_speech, recovered_words, silent_insertions, words_in
from seek import cut_window
from toy_longform import TIMESTAMP_BEGIN


def ts(seconds):
    return TIMESTAMP_BEGIN + round(seconds / 0.02)


def test_worked_example_drops_the_unfinished_segment():
    tokens = [ts(0), 5, ts(25.1), ts(25.1), 6, 7, ts(27.34), ts(28.0), 8, 9]
    cut = cut_window(tokens, 3000)
    assert cut.advance == 2734, "HINT: 2 mel frames per encoder position, up to the last complete timestamp."
    assert cut.segments == [(0.0, 25.1, (5,)), (25.1, 27.34, (6, 7))], "HINT: what follows the last pair is unfinished."


def test_single_timestamp_ending_consumes_the_window():
    tokens = [ts(0), 5, ts(4), ts(5), 6, ts(9.5)]
    cut = cut_window(tokens, 3000)
    assert cut.advance == 3000, "HINT: the output ended with text and one timestamp: no speech followed."
    assert cut.segments == [(0.0, 4.0, (5,)), (5.0, 9.5, (6,))], "HINT: the last segment is complete here."


def test_output_that_ends_with_a_pair():
    cut = cut_window([ts(0), 5, ts(29.98), ts(29.98)], 3000)
    assert cut.advance == 2998 and cut.segments == [(0.0, 29.98, (5,))], "HINT: a new segment was opened, then cut off."


@pytest.mark.parametrize("tokens,segment", [
    ([ts(1), 5, 6], (1.0, 30.0, (5, 6))), ([5, 6], (0.0, 30.0, (5, 6))), ([ts(1), 5, ts(3)], (1.0, 3.0, (5,)))])
def test_without_a_pair_the_window_is_consumed(tokens, segment):
    cut = cut_window(tokens, 3000)
    assert cut.advance == 3000 and cut.segments == [segment], "HINT: rule 2 in the docstring."


def test_short_last_window_and_empty_output():
    assert cut_window([ts(0), 5], 1200) == type(cut_window([], 1200))([(0.0, 12.0, (5,))], 1200), \
        "HINT: the last window of a file is shorter than 30 s."
    assert cut_window([], 3000).segments == [] and cut_window([], 3000).advance == 3000
    assert cut_window([ts(0), ts(4)], 3000).segments == [], "HINT: a segment without text is not a segment."


SPEECH = [(0.0, 4.0), (10.0, 11.0)]


def test_silent_insertions():
    segments = [(0.5, 3.0, ["a", "b"]), (5.0, 7.0, ["thank", "you"]), (4.0, 5.0, ["x"]), (6.0, 12.0, ["p", "q", "r"])]
    assert silent_insertions(segments, SPEECH) == 3, "HINT: touching is not overlap; partial overlap counts nothing."
    assert silent_insertions(segments, []) == 8


def test_recovered_words():
    segments = [(9.0, 10.5, ["yes", "yes"]), (10.5, 12.0, ["no"]), (20.0, 21.0, ["maybe"])]
    assert recovered_words((10.0, 11.0, ["yes", "no", "maybe"]), segments) == 2, \
        "HINT: only segments that overlap the utterance, each word once per occurrence."
    assert recovered_words((10.0, 11.0, ["yes"] * 3), segments) == 2


def test_words_lost_in_a_span():
    u = [(0.0, 4.0, ["a"] * 5), (29.0, 32.0, ["b"] * 3), (40.0, 41.0, ["c"])]
    assert words_in((0.0, 30.0), u) == 5 and words_in((30.0, 60.0), u) == 4, "HINT: assign each utterance once."


def test_concentration_needs_a_denominator():
    windows = [(0.9, 2), (0.7, 0), (0.6, 3), (0.1, 1), (0.0, 0), (0.2, 0)]
    got = insertion_rate_by_no_speech(windows, 0.6)
    assert got == {"high": (2, 2, 1.0), "low": (4, 4, 1.0)}, "HINT: strictly above the threshold is high."
    assert insertion_rate_by_no_speech([(0.1, 1)], 0.6)["high"] == (0, 0, 0.0)
