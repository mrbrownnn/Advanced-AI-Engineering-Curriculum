import numpy as np
import pytest

from collective_model import (all_reduce_time, bus_factor, fit_all_reduce, largest_all_reduce_time_to_match,
                              message_bytes, step_time)

INTRA, CROSS = (15e-6, 200e9), (40e-6, 20e9)     # Lesson 20.2: assumed links


def test_bus_factors():
    assert [bus_factor("all_reduce", n) for n in (2, 4, 8)] == [1, 1.5, 1.75], "HINT: 2(n-1)/n."
    assert bus_factor("all_gather", 4) == bus_factor("reduce_scatter", 4) == bus_factor("all_to_all", 4) == 0.75
    assert bus_factor("broadcast", 8) == bus_factor("reduce", 8) == 1
    with pytest.raises(ValueError):
        bus_factor("send", 2)


def test_guided_practice_bandwidth():
    size, algorithm_b = 32 * 2**20, 80e9
    t = all_reduce_time(size, 4, 0.0, algorithm_b * bus_factor("all_reduce", 4))
    assert t == pytest.approx(0.4194e-3, rel=1e-3), "HINT: algorithm bandwidth is S / T, bus bandwidth is 1.5 times that."


def test_worked_example_times():
    s = message_bytes(64, 8192, 2)
    assert s == 1_048_576
    assert all_reduce_time(s, 4, *INTRA) == pytest.approx(22.86e-6, rel=1e-3), "HINT: S is the full tensor, not a shard."
    assert all_reduce_time(s, 8, *CROSS) == pytest.approx(131.75e-6, rel=1e-3)
    assert all_reduce_time(message_bytes(2048, 8192, 2), 4, *INTRA) == pytest.approx(266.66e-6, rel=1e-3)
    assert all_reduce_time(0, 4, *INTRA) == 15e-6, "HINT: a zero-byte all-reduce still has to start."
    assert all_reduce_time(s, 1, *INTRA) == 0, "HINT: one rank has nobody to talk to."


@pytest.mark.parametrize("n,link,step_ms,speedup", [(4, INTRA, 18.66, 3.22), (8, INTRA, 11.37, 5.28), (8, CROSS, 28.58, 2.10)])
def test_step_time_table(n, link, step_ms, speedup):
    got = step_time(0.060, n, 80, all_reduce_time(2**20, n, *link))
    assert got * 1e3 == pytest.approx(step_ms, abs=0.01), "HINT: 160 all-reduces per step for 80 layers."
    assert 0.060 / got == pytest.approx(speedup, abs=0.01)


def test_break_even_all_reduce():
    t = largest_all_reduce_time_to_match(0.01866, 0.060, 8, 80)
    assert t == pytest.approx(69.75e-6, rel=1e-3) and step_time(0.060, 8, 80, t) == pytest.approx(0.01866)
    assert largest_all_reduce_time_to_match(0.007, 0.060, 8, 80) == 0, "HINT: compute alone already needs 7.5 ms."


SIZES = [2**k for k in range(14, 27, 2)]


@pytest.mark.parametrize("n", [2, 4, 8])
def test_fit_recovers_exact_parameters(n):
    times = [2e-4 + 2 * (n - 1) / n * s / 3e9 for s in SIZES]
    alpha, b = fit_all_reduce(SIZES, times, n)
    assert (alpha, b) == (pytest.approx(2e-4), pytest.approx(3e9)), "HINT: the factor depends on n; b_bus must not."


def test_fit_is_not_ruled_by_the_largest_message():
    times = [2e-4 + s / 3e9 for s in SIZES]
    times[-1] *= 1.10
    alpha, b = fit_all_reduce(SIZES, times, 2)
    assert alpha == pytest.approx(2e-4, rel=0.1), \
        "HINT: 10% noise on 64 MiB is 2 ms, ten times alpha. Weight the errors as the docstring says."
    assert b == pytest.approx(3e9, rel=0.1)
    assert np.isfinite(b)
