"""The cost model, timing on an asynchronous device, a queue, and dominance."""
import numpy as np
import pytest

from device import Accelerator, Times
from serving import fifo_latency, frontier, gain_at, image_ms, time_stages

T = Times()


def test_worked_example():
    full, fast = image_ms(T, 50, cfg=True), image_ms(T, 4, cfg=False)
    assert (full, fast) == (3075, 235), "HINT: batched guidance costs t_d(2) per step at b = 1."
    assert image_ms(T, 50, cfg=True, batched=False) == 4075, "HINT: separate branches are two calls on b elements."


def test_batch_and_interval():
    assert image_ms(T, 4, cfg=False, b=4) == pytest.approx((4 * 100 + 30 + 240) / 4), "HINT: divide the whole batch time."
    assert image_ms(T, 10, cfg=True, b=4) == pytest.approx((10 * 180 + 30 + 240) / 4), "HINT: t_d takes g * b elements."
    assert image_ms(T, 30, cfg=True, guided_steps=12) == 18 * 40 + 12 * 60 + 75, "HINT: count both kinds of step."
    assert image_ms(T, 30, cfg=True, guided_steps=0) == image_ms(T, 30, cfg=False)
    assert image_ms(T, 30, cfg=False, guided_steps=12) == image_ms(T, 30, cfg=False), "HINT: no CFG, no second branch."


def test_stage_times_are_the_device_times():
    stages = {"text": 15.0, "denoiser": 160.0, "vae": 60.0}
    got = time_stages(Accelerator(stages), list(stages), repeats=5, warmup=2)
    assert {k: len(v) for k, v in got.items()} == {k: 5 for k in stages}
    for name, ms in stages.items():
        assert got[name] == pytest.approx([ms] * 5, abs=1), \
            f"{name}: {got[name]}, expected about {ms}. HINT: is the device idle when you read the clock, and warm?"


def test_work_queued_before_the_measurement_is_not_counted():
    device = Accelerator({"vae": 60.0, "other": 500.0})
    device.launch("other")
    got = time_stages(device, ["vae"], repeats=1, warmup=0)
    assert got["vae"][0] == pytest.approx(860, abs=1), "HINT: synchronize before the first clock read too."


def test_fifo():
    assert fifo_latency([0, 10, 100], [50, 50, 50]).tolist() == [50, 90, 50], "HINT: request 2 waits, request 3 does not."
    assert fifo_latency([0, 0, 0], [10, 20, 30]).tolist() == [10, 30, 60]
    assert fifo_latency([0, 500], [50, 50]).tolist() == [50, 50], "HINT: the device cannot start a request before it arrives."


def test_gain():
    slow, fast = np.array([100.0, 300.0, 200.0]), np.array([20.0, 10.0, 30.0])
    assert gain_at(slow, fast, 0.5) == 10 and gain_at(slow, fast, 1.0) == 10, "HINT: take each quantile separately."


def test_frontier():
    points = {"slow good": (10, 1), "fast bad": (1, 10), "dominated": (10, 2), "middle": (5, 5), "worse": (6, 6)}
    assert frontier(points) == ["fast bad", "middle", "slow good"], "HINT: equal cost and worse quality is dominated."
    assert set(frontier({"a": (1, 1), "b": (1, 1)})) == {"a", "b"}, "HINT: equal points do not dominate each other."
