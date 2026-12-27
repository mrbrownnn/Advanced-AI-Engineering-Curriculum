import pytest

from reorder import AdaptiveTarget, ReorderBuffer


def feed(seqs, *args):
    b = ReorderBuffer(*args)
    return [(s, b.add(s)) for s in seqs]


def test_steady_hold():
    log = feed(range(10), 16, 4)
    assert [r for _, r in log[:5]] == [[], [], [], [], [0]], \
        "HINT: three complete frames stay back, and packet 4 is what completes frame 3."
    assert all(r == [s - 4] for s, r in log[4:]), "HINT: then one out for one in."
    assert feed(range(3), 16, 0)[1][1] == [0], "HINT: without prefetch a frame leaves when it is complete."


def test_reordering_is_repaired():
    out = [f for _, r in feed([0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 10, 11], 16, 4) for f in r]
    assert out == list(range(8)), "HINT: release by sequence number, not by arrival."


def test_late_packets_are_ignored():
    b = ReorderBuffer(16, 1)
    for s in (10, 11, 12):
        b.add(s)
    assert b.add(9) == [] and b.add(10) == [] and b.add(13) == [12], "HINT: before origin means too late."


def test_one_lost_packet_stalls_until_overflow():
    log = {s: r for s, r in feed([s for s in range(40) if s != 10], 16, 4)}
    assert log[9] == [5] and all(log[s] == [] for s in range(11, 22)), "HINT: audio has no timer. It waits."
    assert log[22] == [6, 7, 8], "HINT: overflow counts from origin and releases every complete frame."
    assert all(log[s] == [] for s in (23, 24)), "HINT: frame 9 never became complete: packet 10 would have ended it."
    assert log[25][0] == 11 and log[25][-1] == 21, "HINT: after the drop, go on at the next packet that is held."
    released = [f for r in log.values() for f in r]
    assert released == sorted(released) and {9, 10}.isdisjoint(released)


def test_jump_far_ahead():
    b = ReorderBuffer(16, 4)
    b.add(0)
    assert b.add(50) == [] and b.origin == 50, "HINT: nothing held fits, so start again at the new packet."


def test_capacity_is_checked():
    with pytest.raises(AssertionError):
        ReorderBuffer(12, 4)


def test_adaptive_target():
    t = AdaptiveTarget()
    assert {round(t.update(7.0 + 0.02 * n, 0.02 * n), 6) for n in range(50)} == {0.02}, \
        "HINT: a constant delay, however large, needs only one bucket."
    for n in range(50, 250):
        target = t.update(7.0 + 0.02 * n + (0.11 if n % 5 == 0 else 0.0), 0.02 * n)
    assert target == pytest.approx(0.12), "HINT: 20% of the packets are 110 ms late, and that is above 5%."
    for n in range(250, 700):
        target = t.update(7.0 + 0.02 * n, 0.02 * n)
    assert target == pytest.approx(0.02), "HINT: old jitter must be forgotten."


def test_target_is_relative_to_the_smallest_delay():
    t = AdaptiveTarget()
    out = [t.update(0.02 * n + (0.1 if n < 3 else 0.0), 0.02 * n) for n in range(60)]
    assert min(out) >= 0.02 - 1e-9 and out[-1] == pytest.approx(0.02), \
        "HINT: a slow first packet is not the baseline. Look for the minimum in the window each time."


def test_target_ignores_a_rare_late_packet():
    t = AdaptiveTarget()
    out = [t.update(0.02 * n + (0.5 if n == 150 else 0.0), 0.02 * n) for n in range(200)]
    assert max(out) == pytest.approx(0.02), "HINT: it is a quantile, not a maximum."
