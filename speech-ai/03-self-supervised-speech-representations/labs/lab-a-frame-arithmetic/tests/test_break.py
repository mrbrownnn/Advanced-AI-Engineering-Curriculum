"""BREAK: starter/bugged_stream.py runs and returns frames. Measure it against offline audio."""
import pytest
import torch
from bugged_stream import StreamingFrontEnd
from convstack import KERNELS, STRIDES, ConvStack

WAVE = torch.randn(24000, generator=torch.Generator().manual_seed(3))


def stream(chunk):
    model = ConvStack(channels=4, seed=1)
    s, out = StreamingFrontEnd(model, KERNELS, STRIDES), []
    for i in range(0, len(WAVE), chunk):
        out += s.push(WAVE[i:i + chunk])
    with torch.no_grad():
        return out, model(WAVE[None])[0]


@pytest.mark.parametrize("chunk", [160, 320, 480, 1000, 1600, 4096])
def test_streaming_equals_offline(chunk):
    out, offline = stream(chunk)
    assert len(out) == len(offline), \
        f"HINT: chunk {chunk}: {len(out)} streamed frames, {len(offline)} offline. Account for every input sample."
    worst = max(float((f - g).abs().max()) for (_, f), g in zip(out, offline))
    assert worst < 1e-5, f"HINT: chunk {chunk}: features differ by {worst:.3g}. Which samples did frame i see?"
    assert out[-1][0] == pytest.approx(20.0 * (len(offline) - 1)), "HINT: frame i starts at i jumps."
