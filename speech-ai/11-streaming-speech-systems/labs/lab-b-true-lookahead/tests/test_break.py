"""BREAK: starter/bugged_stream.py runs, is causal, and gives slightly wrong outputs.

Needs your chunk_mask and conv_reads. Measure it, find the cause, and fix it in place.
"""
import pytest
import torch

from bugged_stream import StreamingEncoder
from toy_encoder import ToyEncoder

X = torch.randn(48, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("chunk,left", [(8, -1), (8, 1), (4, 2), (2, -1)])
def test_streaming_equals_the_masked_forward_pass(chunk, left):
    model = ToyEncoder(layers=3, kernel=5).double()
    stream = StreamingEncoder(model, chunk, left)
    got = torch.cat([stream.step(c) for c in X.split(chunk)])
    with torch.no_grad():
        gap = (got - model(X, chunk, left)).abs().amax(1)
    assert gap.max() < 1e-9, (f"chunk={chunk}, left={left}: largest gap {gap.max():.3f}. HINT: print the gap by "
                              "position inside the chunk, then for a model with one layer.")


def test_caches_stay_bounded():
    model = ToyEncoder(layers=2, kernel=5).double()
    stream = StreamingEncoder(model, 4, 2)
    for c in X.split(4):
        stream.step(c)
    assert all(len(c) == 8 for c in stream.att_cache) and all(len(c) == 4 for c in stream.conv_cache), \
        "HINT: the fix must not keep the whole past."
