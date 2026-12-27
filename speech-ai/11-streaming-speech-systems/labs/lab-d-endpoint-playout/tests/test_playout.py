import numpy as np
import pytest

from network import Chunk, tts_stream
from playout import arrival_bound, constant_rate_bound, play, ttfa, words_before_start


def test_ttfa_worked_examples():
    assert ttfa(12, 8, 0.15, 0.05, 0.10) == pytest.approx(1.80), "HINT: the text wait is words / rate."
    assert ttfa(3, 8, 0.15, 0.05, 0.10) == pytest.approx(0.675)


def test_words_before_start():
    assert words_before_start("Dr. Lee is in. Go on.", "sentence") == 4, "HINT: 'Dr.' does not end a sentence."
    assert words_before_start("It costs 3.50 today! Yes.", "sentence") == 4
    assert words_before_start("no full stop here", "sentence") == 4, "HINT: then the whole text is needed."
    assert words_before_start("one two three four", "stream", 2) == 3 and words_before_start("Yes.", "stream", 2) == 1


def test_constant_rate_bound():
    h = "HINT: below real time only the start and the jitter count."
    assert constant_rate_bound(0.15, 0.5, 8, 0.10) == pytest.approx(0.25), h
    assert constant_rate_bound(0.15, 1.25, 8, 0.10) == pytest.approx(2.25), h
    assert constant_rate_bound(0.50, 0.5, 8, 0.10) == pytest.approx(0.60), h


def test_arrival_bound():
    c = [Chunk(0, 1, 0.5), Chunk(1, 1, 1.0), Chunk(2, 1, None), Chunk(3, 1, 3.9)]
    assert arrival_bound(c) == pytest.approx(0.9), "HINT: any chunk can be the worst one, not only the first."


def test_play_counts_gaps_and_shifts_the_rest():
    c = [Chunk(0, 1, 0.5), Chunk(1, 1, 2.0), Chunk(2, 1, 2.8), Chunk(3, 1, 4.5)]
    p = play(c, 0.5)
    assert p["underruns"] == 2 and p["gap_s"] == pytest.approx(1.0), \
        "HINT: after a stall the later chunks are needed later too."
    assert p["end_s"] == pytest.approx(5.5), "HINT: delay + audio + gaps."
    late_start = play([Chunk(0, 1, 0.5)], 0.2)
    assert late_start["underruns"] == 1 and late_start["gap_s"] == pytest.approx(0.3), "HINT: the first chunk can be late."
    lost = play([Chunk(0, 1, 0.5), Chunk(1, 1, None), Chunk(2, 1, 2.5)], 0.5)
    assert (lost["underruns"], lost["lost"]) == (0, 1), "HINT: do not wait for audio that never comes."


@pytest.mark.parametrize("rho", [0.5, 1.2])
def test_bound_is_exactly_enough(rho):
    for seed in range(20):
        c = tts_stream(np.random.default_rng(seed), 6.0, rho=rho, jitter_s=0.03, loss=0.05)
        b = arrival_bound(c)
        assert play(c, b)["underruns"] == 0, "HINT: at the bound nothing is late."
        assert play(c, b - 0.01)["underruns"] >= 1, "HINT: below the bound something must be late."
