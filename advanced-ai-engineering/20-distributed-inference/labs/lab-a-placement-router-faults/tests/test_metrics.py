import pytest

from fleet import Job
from metrics import goodput, p99


def job(ttft, tpot, done=True):
    return Job(0, 0, 0.0, 0, 0, 0, first_s=ttft if done else None, finish_s=ttft + 10 * tpot if done else None,
               output_tokens=11)


def test_goodput_is_joint_and_per_window():
    jobs = [job(0.5, 0.02), job(0.5, 0.09), job(2.0, 0.02), job(0, 0, done=False)]
    assert goodput(jobs, 1.0, 0.04, 2.0) == pytest.approx(0.5), \
        "HINT: one request met both limits in a 2 s window. Meeting one limit is not enough."


def test_p99_nearest_rank():
    assert p99(range(1, 101)) == 99, "HINT: 99 of the 100 values are <= 99."
    assert p99([3.0]) == 3.0
    assert p99(range(1, 151)) == 149, "HINT: 0.99 * 150 = 148.5, and rank 148 covers too few values."
