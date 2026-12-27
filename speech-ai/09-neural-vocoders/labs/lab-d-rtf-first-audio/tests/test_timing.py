"""Timing arithmetic with a fake clock. No test reads the real clock."""
import pytest

from streaming import chunk_plan
from timing import nearest_rank, playback_gaps, ready_times, rtf, time_calls

HOP, FS = 256, 25600                  # one frame lasts 10 ms


class Fake:
    """Each call takes the next cost. The first call is slow."""

    def __init__(self, costs):
        self.now, self.costs = 100.0, list(costs)

    def clock(self):
        return self.now

    def call(self):
        self.now += self.costs.pop(0)


def test_time_calls_separates_warmup():
    fake = Fake([5, 2, 1, 1, 3])
    warm, measured = time_calls(fake.call, fake.clock, 2, 3)
    assert warm == pytest.approx([5, 2]) and measured == pytest.approx([1, 1, 3]), "HINT: one duration per call."
    assert not fake.costs, "HINT: warmup + repeats calls, no more and no fewer."


def test_rtf():
    assert rtf(0.215, 8 * 22050, 22050) == pytest.approx(0.0269, abs=5e-5), "HINT: compute over audio duration."


def test_nearest_rank():
    v = list(range(1, 21))[::-1]
    assert (nearest_rank(v, 0.5), nearest_rank(v, 0.95), nearest_rank(v, 1.0)) == (10, 19, 20), \
        "HINT: the 19th of 20 values covers 95%."
    assert nearest_rank([7.0], 0.95) == 7.0 and nearest_rank([1, 2, 3], 0.5) == 2


def test_first_audio_waits_for_the_lookahead_only():
    plan = chunk_plan(20, 5, 3, 2)
    assert ready_times(plan, [0.004] * 4, HOP, FS)[0] == pytest.approx(0.074), \
        "HINT: 5 + 2 frames of 10 ms, then the compute. Left context is already there."


def test_ready_times_queue_behind_slow_steps():
    plan = chunk_plan(20, 5, 3, 2)
    assert ready_times(plan, [0.12, 0.01, 0.01, 0.01], HOP, FS) == pytest.approx([0.19, 0.20, 0.21, 0.22]), \
        "HINT: a step also waits for the step before it."
    assert ready_times(plan, [0.001] * 4, HOP, FS)[-1] == pytest.approx(0.201), "HINT: no lookahead after the end."


def test_playback_gaps():
    plan = chunk_plan(20, 5, 0, 0)
    assert playback_gaps(plan, [0.06, 0.10, 0.15, 0.20], HOP, FS) == pytest.approx([0, 0, 0])
    gaps = playback_gaps(plan, [0.06, 0.13, 0.17, 0.23], HOP, FS)
    assert gaps == pytest.approx([0.02, 0, 0]), "HINT: after a gap, later audio is due later."
    assert playback_gaps(chunk_plan(5, 5, 0, 0), [1.0], HOP, FS) == []
