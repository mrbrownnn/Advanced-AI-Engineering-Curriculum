import pytest

from capacity import fit_slope, predicted_slope
from load import Job, batch_seconds
from server import serve


def jobs(*pairs):
    return [Job(i, ready, service, 0.0) for i, (ready, service) in enumerate(pairs)]


def test_plain_queue():
    d = serve(jobs((0, 1), (0.5, 1), (5, 1)))
    assert [(x.start, x.finish) for x in d] == [(0, 1), (1, 2), (5, 6)], \
        "HINT: start at the later of 'ready' and 'device free'."
    assert [x.lag for x in d] == pytest.approx([1, 1.5, 1]) and all(x.batch == 1 for x in d)


def test_batch_closes_when_full_or_after_the_wait():
    js = jobs((0, 1), (0.1, 1), (0.2, 1), (3, 1))
    d = serve(js, batch_max=2, batch_wait_s=1.0)
    assert [x.start for x in d[:2]] == [0.1, 0.1], "HINT: a full batch does not wait any longer."
    assert d[0].finish == pytest.approx(0.1 + batch_seconds(js[:2])), "HINT: use batch_seconds."
    assert d[2].batch == 1 and d[2].start == pytest.approx(max(1.2, d[0].finish)), \
        "HINT: the wait counts from the opening job's ready time, not from when the device is free."
    assert d[3].start == pytest.approx(4.0), "HINT: a lone last job still waits batch_wait_s."


def test_a_busy_device_collects_a_batch_without_waiting():
    d = serve(jobs((0, 2), (0.5, 1), (1.0, 1), (1.9, 1)), batch_max=8, batch_wait_s=0.0)
    assert [x.batch for x in d] == [1, 3, 3, 3] and d[1].start == 2, \
        "HINT: everything that is ready at the start may join."


def test_order_and_conservation():
    js = jobs(*[(0.1 * i, 0.25) for i in range(50)])
    for kw in ({}, {"batch_max": 4, "batch_wait_s": 0.3}):
        d = serve(js, **kw)
        assert [x.job.stream for x in d] == list(range(50)), "HINT: every job once, in order."
        starts = sorted({(x.start, x.finish) for x in d})
        assert all(b[0] >= a[1] - 1e-12 for a, b in zip(starts, starts[1:])), "HINT: one batch at a time."
        assert all(x.start >= x.job.ready for x in d), "HINT: a job cannot start before its audio exists."


def test_overload_slope():
    d = serve(jobs(*[(0.2 * i, 0.25) for i in range(2000)]))
    slope = fit_slope([x.job.ready for x in d], [x.lag for x in d])
    assert slope == pytest.approx(predicted_slope(0.25 / 0.2), abs=1e-6), "HINT: R - 1 per second of ARRIVAL time."
