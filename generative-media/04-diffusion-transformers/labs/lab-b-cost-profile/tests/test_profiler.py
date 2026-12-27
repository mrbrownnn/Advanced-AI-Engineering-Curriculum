"""Timing on a device that returns before the work is done."""
import math

from profiler import fraction_of_peak, local_exponents, measure, vae_share
from sim_device import LAUNCH_SECONDS, SimDevice


def test_each_sample_covers_exactly_its_own_work():
    device = SimDevice()
    device.submit(5.0)                       # somebody else's work is still in the queue
    durations = iter([3.0, 2.0, 0.5, 0.7, 0.6])
    got = measure(lambda: device.submit(next(durations)), device.now, device.synchronize, warmup=2, repeats=3)
    want = [d + LAUNCH_SECONDS for d in (0.5, 0.7, 0.6)]
    assert len(got) == 3 and all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(got, want)), \
        f"got {got}, want {want}. HINT: too small means the clock was read before the work ended; too large in the " \
        "first sample means older work was still queued."


def test_queued_work_without_warmup():
    device = SimDevice()
    device.submit(5.0)
    got = measure(lambda: device.submit(1.0), device.now, device.synchronize, warmup=0, repeats=1)
    assert math.isclose(got[0], 1.0 + LAUNCH_SECONDS), "HINT: empty the queue before you start the clock."


def test_exponents_are_local():
    n = [1, 2, 4, 16]
    assert all(math.isclose(e, 2) for e in local_exponents(n, [3 * v ** 2 for v in n])), \
        "HINT: a constant factor must not change the slope."
    bent = local_exponents(n, [1, 2, 8, 128])
    assert [round(e, 6) for e in bent] == [1, 2, 2], f"{bent}. HINT: one slope per pair of neighbours, not one fit."


def test_vae_share():
    assert math.isclose(vae_share(0.02, 50, 0.25), 0.2), "HINT: 1 s of denoising and 0.25 s of decode."
    assert vae_share(0.02, 10, 0.25) > vae_share(0.02, 250, 0.25), "HINT: fewer steps make the fixed cost visible."


def test_fraction_of_peak():
    assert math.isclose(fraction_of_peak(2e12, 0.1, 40e12), 0.5), "HINT: FLOP/s achieved over FLOP/s available."
