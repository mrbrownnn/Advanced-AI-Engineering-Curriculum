"""Chunk grid, overlap-add, count, and reconstruction."""
import numpy as np
import pytest

from pipeline import chunk_starts, overlap_add, reconstruct, speaker_count
from pipekit import V1, meeting, run


def test_chunk_budget():
    # One hour at 0.1 s frames (Lesson 7.6).
    for size, hop, n in ((100, 10, 3591), (160, 16, 2241), (100, 20, 1796)):
        assert len(chunk_starts(36000, size, hop)) == n, "HINT: floor((T - D) / hop) + 1 when nothing is left over."


def test_no_audio_is_lost():
    assert chunk_starts(105, 50, 20) == [0, 20, 40, 60], "HINT: the third chunk ends at 90. Who covers 90-104?"
    assert chunk_starts(30, 50, 20) == [0], "HINT: a file shorter than one chunk still has one."
    assert chunk_starts(90, 50, 20) == [0, 20, 40]


def test_overlap_add_is_a_mean():
    x = np.stack([np.full((4, 2), v) for v in (1.0, 3.0, 5.0)])
    out = overlap_add(x, [0, 2, 4], 7)
    assert out[:, 0].tolist() == [1, 1, 2, 2, 4, 4, 5], "HINT: divide by the number of chunks that cover each frame."
    assert overlap_add(np.ones((1, 3)), [0], 5).tolist() == [1, 1, 1, 0, 0]


def test_count_before_averaging():
    local = np.zeros((2, 4, 3), bool)
    local[0, :, 0] = True                    # the same person sits in slot 0 of one chunk
    local[1, :, 2] = True                    # and in slot 2 of the next
    assert speaker_count(local, [0, 0], 4).tolist() == [1] * 4, "HINT: slots have no fixed meaning across chunks."
    local[0, :2, 1] = True
    assert speaker_count(local, [0, 0], 4).tolist() == [2, 2, 1, 1], "HINT: 1.5 rounds up to 2."


def test_reconstruct():
    scores = np.array([[.2, .9, .5], [.2, .9, .5], [0, .3, 0], [.4, .4, .4]])
    out = reconstruct(scores, [1, 2, 3, 2])
    assert out.tolist() == [[False, True, False], [False, True, True], [False, True, False], [True, True, False]], \
        "HINT: take the top count[t], but never a score of 0."


def test_pipeline_stages_and_shapes():
    ref, shapes = meeting(0, 3, 60.0), {}
    hyp = run(ref, V1, 60.0, 0, hook=lambda name, value, ms: shapes.setdefault(name, value.shape))
    assert shapes["segmentation"] == (51, 100, 3) and shapes["speaker_counting"] == (600,)
    assert shapes["reconstruction"][0] == 600 and len(hyp) > 5
    assert shapes["embeddings"][0] <= 51 * 3 and shapes["clustering"] == shapes["embeddings"][:1]
    assert max(b for _, b, _ in hyp) <= 60.0 + 1e-6, "HINT: the last chunk may run past the end of the file."
