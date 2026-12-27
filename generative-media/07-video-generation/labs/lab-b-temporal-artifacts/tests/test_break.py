"""BREAK: starter/bugged_stream.py runs, returns the right number of frames, and is wrong."""
import numpy as np
import pytest

from bugged_stream import decode_streaming, stream_decode
from pipeline import scene
from toy_vae import decode, encode

HINT = ("HINT: the quiet background passes. Track something that moves, frame by frame, against the plain "
        "decode, and note the first frame where they part.")


@pytest.mark.parametrize("frames,chunk", [(97, 3), (97, 4), (49, 1), (33, 20)])
def test_stream_equals_plain_decode(frames, chunk):
    z = encode(scene("passing", frames)[0])
    got, want = decode_streaming(z, chunk), decode(z)
    assert got.shape == want.shape, "HINT: every frame once, none missing."
    assert np.abs(got - want).max() < 1e-9, f"chunk={chunk}: max error {np.abs(got - want).max():.3f}. {HINT}"


def test_stream_still_works_in_pieces():
    z = encode(scene("passing", 97)[0])
    sizes = [len(p) for p in stream_decode(z, 3)]
    assert len(sizes) == 9 and max(sizes) <= 12, "HINT: the fix must not decode the whole clip at once."
