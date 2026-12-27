import numpy as np
import pytest

from masks import (algorithmic_latency, chunk_mask, compose, conv_reads, lookahead_frames, stack_reads,
                   training_chunk)


def test_chunk_mask_worked_examples():
    want = [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
    assert chunk_mask(4, 2).astype(int).tolist() == want, "HINT: a frame sees its whole chunk and the past."
    assert chunk_mask(6, 2, 1)[5].astype(int).tolist() == [0, 0, 1, 1, 1, 1], "HINT: left counts chunks."
    assert chunk_mask(6, 2, 0)[4].astype(int).tolist() == [0, 0, 0, 0, 1, 1], "HINT: left = 0 is the own chunk only."
    assert chunk_mask(5, 3).sum(1).tolist() == [3, 3, 3, 5, 5], "HINT: the last chunk may be short."
    assert chunk_mask(24, 4, 1).sum(1).max() == 8, "HINT: the width is bounded by (left + 1) * chunk."


def test_conv_reads():
    assert np.flatnonzero(conv_reads(12, 5, "causal", 4)[6]).tolist() == [2, 3, 4, 5, 6], "HINT: no future frame."
    assert np.flatnonzero(conv_reads(12, 5, "symmetric", 4)[6]).tolist() == [4, 5, 6, 7, 8]
    assert np.flatnonzero(conv_reads(12, 5, "chunk", 4)[6]).tolist() == [4, 5, 6, 7], "HINT: 7 ends the chunk."
    assert np.flatnonzero(conv_reads(12, 5, "chunk", 4)[4]).tolist() == [2, 3, 4, 5, 6], \
        "HINT: only the future is cut at the chunk; the past is free."


def test_composition_order_and_growth():
    m = chunk_mask(12, 4)
    assert (compose(compose(m, m), m) == m).all(), "HINT: depth cannot cross a chunk end."
    r = np.tril(np.ones((12, 12), bool), 1)
    assert np.flatnonzero(compose(compose(r, r), r)[0]).max() == 3, "HINT: one frame per layer adds up."
    a, b = np.zeros((3, 3), bool), np.zeros((3, 3), bool)
    a[0, 1] = b[1, 2] = True
    assert compose(a, b)[0, 2] and not compose(b, a).any(), "HINT: output of `later`, input of `earlier`."


@pytest.mark.parametrize("mode", ["causal", "chunk"])
def test_bounded_blocks_stay_inside_the_chunk(mode):
    ahead = lookahead_frames(stack_reads(48, 6, 5, mode, 8))
    assert ahead.tolist() == [7, 6, 5, 4, 3, 2, 1, 0] * 6, "HINT: the first frame of a chunk waits longest."


def test_symmetric_convolution_leaks_with_depth():
    size = 400
    ahead = lookahead_frames(stack_reads(size, 12, 15, "symmetric", 16))
    assert ahead[15] >= 84, "HINT: 7 frames per layer is the least that leaks at a chunk's last frame."
    one = lookahead_frames(stack_reads(size, 1, 15, "symmetric", 16))
    assert one[15] == 1 + 15, "HINT: in one block convolution reads frames that attention already widened."
    past = stack_reads(48, 2, 5, "causal", 4, left=1)
    assert np.flatnonzero(past[40]).min() == 24, "HINT: limited history also adds up over layers."


def test_lookahead_of_plain_matrices():
    assert lookahead_frames(np.tril(np.ones((5, 5), bool))).tolist() == [0] * 5
    assert lookahead_frames(np.ones((4, 4), bool)).tolist() == [3, 2, 1, 0]


def test_algorithmic_latency():
    assert algorithmic_latency(16, 0, 0.04) == pytest.approx((0.64, 0.0, 0.32)), \
        "HINT: do not count the wait inside the chunk twice."
    assert algorithmic_latency(16, 1, 0.048) == pytest.approx((0.768, 0.768, 1.152)), "HINT: A is in whole chunks."


def test_training_chunk_rule():
    h = "HINT: Lesson 11.2: above half of max_len means full context; else the remainder plus 1."
    assert training_chunk(51, 100) == 100, h
    assert training_chunk(50, 100) == 1 and training_chunk(24, 100) == 25 and training_chunk(7, 100) == 8, h
    assert training_chunk(51, 100, full_context=False) == 2, h
    assert {training_chunk(d, 64, 8, False) for d in range(1, 64)} == set(range(1, 9)), h
