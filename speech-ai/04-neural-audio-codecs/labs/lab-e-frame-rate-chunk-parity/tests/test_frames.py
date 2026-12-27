"""Frame arithmetic of Lesson 4.7, chunking on the frame grid, and mismatch by position."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from frames import (boundary_distance, chunked_encode, crop_frames, frame_index, matched_crop, mismatch_by_distance,
                    step_counts)


def test_crop_context():
    assert [crop_frames(0.38, r) for r in (44100 / 512, 50, 12.5, 6.25)] == [32, 19, 4, 2], "HINT: Lesson 4.7 table."
    assert crop_frames(0.29, 100) == 29 and crop_frames(0.57, 100) == 57, "HINT: 0.29 * 100 is below 29 in binary."
    assert matched_crop(19, 6.25) == pytest.approx(3.04) and matched_crop(19, 3.1) == pytest.approx(6.129, abs=1e-3), \
        "HINT: Guided Practice 4.7 (a)."


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 200), st.sampled_from([50, 25, 12.5, 6.25]))
def test_matched_crop_round_trip(frames, rate):
    assert crop_frames(matched_crop(frames, rate), rate) == frames, "HINT: a matched crop holds exactly those frames."


def test_timestamps_use_the_hop():
    assert frame_index(0, 44_100, 512) == 0, "HINT: time 0 is in frame 0."
    assert frame_index(300, 44_100, 512) == 25_839, "HINT: 86 Hz would give 25800. The hop is exact."
    edge = 512 * 1000 / 44_100
    assert frame_index(edge, 44_100, 512) == 1000 and frame_index(edge - 1 / 44_100, 44_100, 512) == 999, \
        "HINT: frame n starts at sample n * hop. Round to a sample first, then divide."


def test_step_counts():
    assert step_counts(12.5, 8, 300) == {"flat": 30_000, "frame": 3_750}, "HINT: Mimi, five minutes."
    assert step_counts(5, 32, 1)["flat"] == 160 and step_counts(5, 32, 1)["frame"] == 5, "HINT: U-Codec example."


def recorder(calls, hop):
    def encode(wave):
        calls.append(len(wave))
        n = -(-len(wave) // hop)
        padded = np.pad(wave, (0, n * hop - len(wave)))
        return padded.reshape(n, hop)[:, :2].astype(int)      # the first two samples name the frame
    return encode


@pytest.mark.parametrize("n,window", [(1000, 200), (1003, 200), (1003, 205), (150, 200), (1000, 1)])
def test_chunks_stay_on_the_frame_grid(n, window):
    calls, wave = [], np.arange(n)
    codes = chunked_encode(recorder(calls, 10), wave, window, 10)
    assert np.array_equal(codes, recorder([], 10)(wave)), \
        "HINT: an encoder without context must give the same codes in chunks. Which windows break the grid?"
    assert sum(calls) == n and all(c % 10 == 0 for c in calls[:-1]), "HINT: encode every sample once."
    assert max(calls) == min(n, -(-window // 10) * 10), "HINT: round the window up, not down."


def test_boundary_distance():
    assert boundary_distance(10, 4).tolist() == [3, 2, 1, 0, 0, 1, 1, 0, 0, 1], \
        "HINT: boundaries before frames 4 and 8. The end of the file is not one."
    assert boundary_distance(5, 5).tolist() == [5] * 5 and boundary_distance(3, 9).tolist() == [3] * 3, \
        "HINT: a single chunk has no boundary inside."


def test_mismatch_by_distance():
    whole = np.zeros((6, 2), int)
    chunked = whole.copy()
    chunked[2] = [1, 0]
    chunked[3] = [1, 1]
    got = mismatch_by_distance(whole, chunked, np.array([2, 1, 0, 0, 1, 5]), 3)
    assert got[:3].tolist() == [[1, .5], [0, 0], [0, 0]], "HINT: one row per distance, one column per level."
    assert got[3].tolist() == [0, 0], "HINT: the last row collects all larger distances."
    empty = mismatch_by_distance(whole, chunked, np.zeros(6, int), 2)
    assert empty[0].tolist() == pytest.approx([1 / 3, 1 / 6]) and np.isnan(empty[1:]).all(), \
        "HINT: no frames at that distance is not the same as no mismatch."
