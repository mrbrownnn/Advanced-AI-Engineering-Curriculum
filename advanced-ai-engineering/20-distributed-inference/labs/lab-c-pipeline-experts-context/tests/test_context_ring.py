import pytest

from context_ring import compute_ms, exchange_ms, ring_elapsed, simulate_context_ring


def test_units():
    assert exchange_ms(1000, 327_680, 10e9, 0.5) == pytest.approx(33.268), "HINT: 327.68 MB at 10 GB/s, plus the setup."
    assert compute_ms(2000, 1e9) == pytest.approx(4.0)
    assert compute_ms(4000, 1e9) == 4 * compute_ms(2000, 1e9), "HINT: pairs of tokens, not tokens."


@pytest.mark.parametrize("n,c,x", [(4, 10, 3), (4, 3, 10), (8, 5, 5), (1, 7, 9)])
def test_formula_matches_simulation(n, c, x):
    got = simulate_context_ring(n, lambda r, k: c, x)
    assert got["elapsed_ms"] == pytest.approx(ring_elapsed(n, c, x)), "HINT: n rounds of compute need n - 1 exchanges."
    assert got["stall_ms"] == pytest.approx([(n - 1) * max(0, x - c)] * n), \
        "HINT: only the part of an exchange that compute does not cover is a stall."


def test_block_is_forwarded_while_computing():
    got = simulate_context_ring(3, lambda r, k: 100.0, 1.0)
    assert got["elapsed_ms"] == pytest.approx(300) and got["stall_ms"] == [0, 0, 0], \
        "HINT: a rank does not wait for its own compute before it passes the block on."


def test_a_slow_rank_does_not_delay_the_blocks():
    got = simulate_context_ring(3, lambda r, k: 20.0 if r == 1 else 4.0, 6.0)
    # Ranks 0 and 2: 4, wait until 6, 10, wait until 12, 16. Rank 1 never waits: 60.
    assert got["elapsed_ms"] == pytest.approx(60) and got["stall_ms"] == pytest.approx([4, 0, 4]), \
        "HINT: the block that a rank passes on is the one it received, not something it computed."


def test_link_is_serial_and_idle_time_is_not_reused():
    got = simulate_context_ring(3, lambda r, k: [1.0, 30.0, 1.0][k], 10.0)
    # Block 1 arrives at 10 (stall 9), work until 40. Block 2 arrived at 20, so there is no stall.
    assert got == {"elapsed_ms": pytest.approx(41), "stall_ms": pytest.approx([9, 9, 9])}
