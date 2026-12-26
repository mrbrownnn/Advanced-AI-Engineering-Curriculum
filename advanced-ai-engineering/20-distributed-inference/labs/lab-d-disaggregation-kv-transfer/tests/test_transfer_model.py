import pytest

from transfer_model import layerwise_tail, link_utilization, sequential_tail, transfer_bytes

SIZE = 327_680 * 8000       # Lesson 20.5


def test_bytes():
    assert transfer_bytes(327_680, 8000) == pytest.approx(2.62144e9)
    assert transfer_bytes(327_680, 8000, 6000) == pytest.approx(0.65536e9), "HINT: cached tokens do not move."


def test_lesson_ttft():
    assert 0.300 + sequential_tail(SIZE, 10e9, 0.005) == pytest.approx(0.5671, abs=1e-4)
    assert 0.300 + sequential_tail(SIZE, 40e9, 0.005) == pytest.approx(0.3705, abs=1e-4)
    assert 0.300 + layerwise_tail(SIZE, 10e9, 0.005, 0.300, 80) == pytest.approx(0.3083, abs=1e-4), \
        "HINT: the link keeps up here, so one layer of 80 remains."


def test_layerwise_on_a_slow_link():
    # 4 layers, 1 s each to compute, 3 s each to send: ready at 1, sent from 1 to 13, prefill ends at 4.
    assert layerwise_tail(12.0, 1.0, 0.5, 4.0, 4) == pytest.approx(9.5), \
        "HINT: 'one layer remains' holds only when the link is as fast as prefill."
    assert layerwise_tail(12.0, 1.0, 0.0, 4.0, 1) == pytest.approx(sequential_tail(12.0, 1.0, 0.0)), \
        "HINT: with one layer both modes are the same."


def test_pool_demand():
    assert link_utilization(20, SIZE, 10e9) == pytest.approx(5.24, abs=0.01)
    assert link_utilization(20, SIZE, 40e9) == pytest.approx(1.31, abs=0.01)
    assert link_utilization(30, transfer_bytes(131_072, 4000, 2000), 12.5e9) == pytest.approx(0.63, abs=0.005)
