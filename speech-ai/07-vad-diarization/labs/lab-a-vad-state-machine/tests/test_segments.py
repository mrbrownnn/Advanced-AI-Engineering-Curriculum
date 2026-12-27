"""The state machine, against Lesson 7.1 and against rules any correct version obeys."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from vad import segments, silence_frames, speech_frames

W = 512
TRACK = [.1] * 3 + [.9] * 10 + [.4] * 2 + [.2] * 3 + [.9] * 5 + [.1] * 6 + [.9] * 7 + [.1] * 6
HSTATE = "HINT: trace the frames on paper: which one sets, clears, or ignores the tentative end?"
HPAD = "HINT: pad only the segments that survived, and look at the neighbours and the audio edges."


def test_worked_example():
    assert segments(TRACK, pad_ms=0) == [(1536, 11776)], HSTATE
    assert segments(TRACK) == [(1056, 12256)], HPAD


def test_single_threshold_loses_the_second_half():
    assert segments(TRACK, neg_threshold=0.5, pad_ms=0) == [(3 * W, 13 * W)], HSTATE


def test_guided_practice_shorter_silence():
    assert segments(TRACK, min_silence_ms=50, pad_ms=0) == [(3 * W, 15 * W)], HSTATE


def test_low_threshold_has_a_floor_on_the_exit():
    probs = [.9] * 10 + [.05] * 30 + [.9] * 10
    assert segments(probs, threshold=0.1, pad_ms=0) == [(0, 50 * W)], \
        "HINT: threshold 0.1 gives an exit threshold of 0.01, never a negative one. 0.05 does not leave speech."
    quiet = [.9] * 10 + [.005] * 30 + [.9] * 10
    assert len(segments(quiet, threshold=0.1, pad_ms=0)) == 2, "HINT: 0.005 is below the floor of 0.01."


def test_frame_counts():
    assert silence_frames(100, 512, 16000) == 4 and speech_frames(250, 512, 16000) == 8, "HINT: Lesson 7.1, step 4."
    assert silence_frames(128, 512, 16000) == 4, "HINT: 128 ms is exactly 4 frames and the rule is >=."
    assert speech_frames(256, 512, 16000) == 9, "HINT: 256 ms is exactly 8 frames and the rule is a strict >."


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 400), st.integers(1, 400), st.sampled_from([(512, 16000), (256, 8000), (320, 16000)]))
def test_frame_counts_describe_the_machine(sil, sp, grid):
    window, sr = grid
    kw = dict(window=window, sr=sr, min_silence_ms=sil, min_speech_ms=sp, pad_ms=0)
    n = speech_frames(sp, window, sr)
    tail = [0.0] * 60
    assert len(segments([.9] * n + tail, **kw)) == 1, f"{n} frames must be kept. {HSTATE}"
    assert segments([.9] * (n - 1) + tail, **kw) == [], f"{n - 1} frames must be dropped. {HSTATE}"
    # A gap of g silent frames closes the segment only when its last frame starts >= sil after its first.
    q, long = silence_frames(sil, window, sr), [.9] * (n + 5)
    assert len(segments(long + [0.0] * (q + 1) + long, **kw)) == 2, f"a gap of {q + 1} frames must close. {HSTATE}"
    assert len(segments(long + [0.0] * q + long, **kw)) == 1, f"a gap of {q} frames must be bridged. {HSTATE}"


def test_open_segment_at_the_end():
    assert segments([.1] * 2 + [.9] * 10) == [(2 * W - 480, 12 * W)], "HINT: speech may still be on when the audio ends."
    assert segments([.1] * 5 + [.9] * 7) == [], "HINT: the length rule also applies to the last segment."


def test_padding_shares_a_short_gap():
    probs = [.9] * 10 + [.1] * 5 + [.9] * 10
    assert segments(probs, pad_ms=100) == [(0, 12 * W + W // 2), (12 * W + W // 2, 25 * W)], HPAD
    assert segments(probs, pad_ms=60) == [(0, 10 * W + 960), (15 * W - 960, 25 * W)], HPAD


@settings(max_examples=80, deadline=None)
@given(st.lists(st.sampled_from([0.0, .2, .4, .6, .9]), min_size=0, max_size=80), st.integers(0, 200))
def test_invariants(probs, pad):
    raw = segments(probs, pad_ms=0)
    out = segments(probs, pad_ms=pad)
    assert len(raw) == len(out), HPAD
    for (a, b), (c, d) in zip(raw, out):
        assert b - a > 4000 and probs[a // W] >= .5, HSTATE
        assert c <= a and d >= b and a - c <= 16 * pad and d - b <= 16 * pad, HPAD
    edges = [t for s in out for t in s]
    assert edges == sorted(edges) and all(0 <= t <= len(probs) * W for t in edges), HPAD
