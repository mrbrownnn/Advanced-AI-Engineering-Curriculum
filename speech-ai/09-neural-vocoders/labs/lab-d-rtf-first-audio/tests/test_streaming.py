"""Chunk plans, exact streaming and edge errors."""
import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from models import HOP, build, features
from streaming import algorithmic_floor, chunk_plan, edge_error, stream

HTRIM = "HINT: drop hop samples for every left-context frame, and everything made from the lookahead."


def test_floor():
    assert algorithmic_floor(8, 2, 256, 22050) == pytest.approx(0.1161, abs=5e-5)
    assert algorithmic_floor(4, 0, 256, 24000) == pytest.approx(0.0427, abs=5e-5), "HINT: frames times hop over rate."


def test_plan_by_hand():
    plan = chunk_plan(10, 4, 3, 2)
    assert [tuple(s) for s in plan] == [(0, 4, 0, 6), (4, 8, 1, 10), (8, 10, 5, 10)], \
        "HINT: context stops at the ends of the utterance; the last chunk is short."


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 60), st.integers(1, 20), st.integers(0, 9), st.integers(0, 9))
def test_plan_emits_every_frame_once(frames, chunk, left, lookahead):
    plan = chunk_plan(frames, chunk, left, lookahead)
    assert [i for s in plan for i in range(s.start, s.stop)] == list(range(frames)), "HINT: each frame once, in order."
    assert all(0 <= s.low <= s.start < s.stop <= s.high <= frames for s in plan), "HINT: stay inside the utterance."


def test_stream_returns_the_right_samples():
    def index_vocoder(mel):                  # sample value = global frame number + position inside the frame
        return (mel[0, 0, :, None] + torch.arange(4) / 4).reshape(-1)
    mel = torch.arange(11.0)[None, None]
    for left, lookahead in ((0, 0), (3, 0), (0, 2), (3, 2)):
        pieces = list(stream(index_vocoder, mel, chunk_plan(11, 4, left, lookahead), 4))
        assert [len(p) for p in pieces] == [16, 16, 12], f"left={left}, lookahead={lookahead}. {HTRIM}"
        assert torch.equal(torch.cat(pieces), index_vocoder(mel)), f"left={left}, lookahead={lookahead}. {HTRIM}"


@pytest.mark.parametrize("kind", ["time-domain", "Fourier"])
def test_enough_context_reproduces_the_offline_output(kind):
    vocoder, mel = build(kind, 32, torch.float64), features(40)
    offline = vocoder(mel).numpy()
    errors = {}
    for context in (0, 12):
        plan = chunk_plan(40, 8, context, context)
        errors[context] = edge_error(offline, torch.cat(list(stream(vocoder, mel, plan, HOP))).numpy(), plan, HOP)
    assert max(errors[12].values()) < 1e-5, f"{errors[12]}. {HTRIM}"
    assert errors[0]["edge"] > 1.5 * errors[0]["inside"] > 0, "HINT: without context the damage is largest at the edges."


def test_edge_error_by_hand():
    offline, streamed = np.ones(40), np.ones(40)
    plan = chunk_plan(4, 2, 0, 0)            # one inner boundary, at sample 20 with hop 10
    streamed[19] += 0.6
    e = edge_error(2 * offline, 2 * streamed, plan, 10, width=2)
    assert e == pytest.approx({"edge": 0.3, "inside": 0.0}), "HINT: `width` samples on both sides, relative to RMS."
    streamed[0] += 0.6
    assert edge_error(offline, streamed, plan, 10, 2)["inside"] == pytest.approx(0.1), \
        "HINT: the start of the clip is not a chunk boundary."
    assert edge_error(offline, streamed, chunk_plan(4, 4, 0, 0), 10, 2)["edge"] == 0
