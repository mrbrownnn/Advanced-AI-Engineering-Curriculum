import pytest

from link import FakeLink
from sender import send_layerwise, send_sequential
from transfer_model import layerwise_tail, sequential_tail


def run(fn, compute, send, layers=4, setup=0.5):
    link = FakeLink(compute, send, setup)
    out = fn(link.compute, layers, link, link.clock)
    assert link.computed == link.sent == list(range(layers)), "HINT: every layer once, in order."
    return out


@pytest.mark.parametrize("compute,send", [(1.0, 0.25), (1.0, 3.0), (2.0, 2.0)])
def test_tails_match_the_model(compute, send):
    seq, lay = run(send_sequential, compute, send), run(send_layerwise, compute, send)
    assert seq["prefill_s"] == lay["prefill_s"] == pytest.approx(4 * compute), \
        "HINT: prefill ends with the last compute call. Sending is not part of it."
    assert seq["tail_s"] == pytest.approx(sequential_tail(4 * send, 1.0, 0.5))
    assert lay["tail_s"] == pytest.approx(layerwise_tail(4 * send, 1.0, 0.5, 4 * compute, 4)), \
        "HINT: send each layer right after its compute call, and stop the prefill clock before the last send."
