import pytest

from measure import collective_time, time_op


class FakeRank:
    """A clock that only moves when something runs."""

    def __init__(self):
        self.t, self.calls, self.k = 0.0, [], 0

    def clock(self):
        return self.t

    def barrier(self):
        self.calls.append("barrier")
        self.t += 5.0

    def op(self):
        self.calls.append("op")
        self.k += 1
        self.t += 100.0 if self.k <= 2 else 1.0 + self.k / 100


def test_warmup_barrier_and_boundaries():
    r = FakeRank()
    got = time_op(r.op, r.barrier, r.clock, reps=3, warmup=2)
    assert got == pytest.approx([1.03, 1.04, 1.05]), \
        "HINT: the first two calls are slow (connections, buffers), and the barrier costs 5.0. Neither belongs here."
    assert r.calls == ["barrier", "op"] * 5, "HINT: every repetition needs the ranks aligned, also the warmup."


def test_the_slowest_rank_ends_the_collective():
    fast_slow = [[1.0, 9.0, 1.0], [2.0, 1.0, 9.0]]
    assert collective_time(fast_slow) == 9.0, \
        "HINT: the slowest rank per repetition is 2, 9, 9. Medians per rank hide who was late."
    assert collective_time([[1.0, 1.0, 50.0]]) == 1.0, "HINT: one outlier must not decide the result."
