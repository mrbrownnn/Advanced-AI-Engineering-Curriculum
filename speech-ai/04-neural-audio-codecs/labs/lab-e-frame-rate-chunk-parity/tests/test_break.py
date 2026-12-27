"""BREAK: starter/bugged_stream.py passes its smoke test and still loses quality in service.

Measure it, find the cause, and fix it in place.
"""
import numpy as np
import pytest

from bugged_stream import DIM, HOP, StreamDecoder

FRAMES = np.random.default_rng(1).normal(size=(60, DIM))
HINT = ("HINT: the audio of an utterance must not depend on how its frames were delivered. Change one "
        "thing about the delivery at a time, and note at which setting the difference appears.")


def decode(sizes, dec=None):
    dec, out, at = dec or StreamDecoder(), [], 0
    for n in sizes:
        out.append(dec.step(FRAMES[at:at + n]))
        at += n
    assert at == len(FRAMES)
    return np.concatenate([*out, dec.finish()])


def test_smoke():
    audio = decode([20, 20, 20])
    assert len(audio) == 60 * HOP and np.isfinite(audio).all(), "HINT: one hop of samples per frame."
    assert np.allclose(audio, decode([60])), HINT


@pytest.mark.parametrize("sizes", [[1] * 60, [2] * 30, [7] * 8 + [4], [3, 1, 40, 2, 1, 13], [59, 1]])
def test_delivery_does_not_change_the_audio(sizes):
    got, want = decode(sizes), decode([60])
    assert len(got) == len(want), "HINT: a fix may not drop or add frames."
    error = np.sqrt(np.mean((got - want) ** 2) / np.mean(want ** 2))
    assert error < 1e-9, f"relative error {error:.3f}. {HINT}"


def test_the_filter_still_has_a_memory():
    frames = FRAMES.copy()
    frames[10] += 1
    a, b = StreamDecoder(), StreamDecoder()
    d = np.concatenate([a.step(f[None]) for f in frames]) - np.concatenate([b.step(f[None]) for f in FRAMES])
    touched = np.flatnonzero(np.abs(d).reshape(-1, HOP).max(1) > 1e-9)
    assert touched.tolist() == list(range(9, 17)), \
        "HINT: a frame influences later output through the causal filter. Work out how far, then compare."


def test_full_reset_after_an_interrupted_utterance():
    dec = StreamDecoder()
    for f in FRAMES[:17]:
        dec.step(f[None])
    dec.reset()
    assert np.allclose(decode([60], dec), decode([60])), "HINT: a reset decoder must equal a new one."
