"""Closed forms. Numbers come from the worked examples of Lessons 27.5 and 27.6."""
import pytest

from accounting import can_start, gen_seconds, overlong_penalty, slot_utilization, step_table, sync_seconds

LENGTHS = [4096] * 461 + [12288] * 46 + [32768] * 5


def test_long_tail_example():
    assert slot_utilization(LENGTHS) == pytest.approx(0.156, abs=5e-4), "HINT: Lesson 27.5 example 1."
    assert gen_seconds(LENGTHS, 30) == pytest.approx(1092.27, abs=0.01), "HINT: the mean length is not what you wait for."


@pytest.mark.parametrize("cap, total, share", [(32768, 1512.3, 0.722), (16384, 966.1, 0.565)])
def test_step_time_example(cap, total, share):
    got = step_table({"gen": gen_seconds([min(x, cap) for x in LENGTHS], 30), "logprob": 120.0, "update": 300.0})
    assert got["total"] == pytest.approx(total, abs=0.1), "HINT: Lesson 27.5 examples 2 and 3."
    assert got["fraction"]["gen"] == pytest.approx(share, abs=1e-3), "HINT: a share of the whole step."
    assert sum(got["fraction"].values()) == pytest.approx(1), "HINT: the stages must cover the step."


def test_sync_example():
    assert sync_seconds(14e9, 50e9) == pytest.approx(0.28) and sync_seconds(14e9, 25e9 / 8) == pytest.approx(4.48), \
        "HINT: Lesson 27.5 example 4."


def test_admission_example():
    assert can_start(6656, 10, 512, 2) and not can_start(6657, 10, 512, 2), "HINT: Lesson 27.6 example 3. n_r starts at 1."
    assert can_start(6657, 11, 512, 2), "HINT: a new version opens a new batch."
    assert can_start(4, 0, 4, 0) and not can_start(5, 0, 4, 0), "HINT: eta = 0 allows exactly one batch per version."


def test_overlong_penalty():
    got = [overlong_penalty(n, 20480, 4096) for n in (100, 16384, 18432, 20480, 30000)]
    assert got == pytest.approx([0, 0, -0.5, -1, -1]), "HINT: Lesson 27.5, 'Length cap and reward'. Clamp both ends."
