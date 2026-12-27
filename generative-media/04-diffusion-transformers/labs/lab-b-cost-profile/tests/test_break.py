"""BREAK: starter/bugged_sampler.py returns a report that adds up and leads to a wrong decision.

Needs your cost_model.py. Measure it, find the cause, and fix it in place.
"""
import math

from bugged_sampler import generate
from sim_device import SimDevice, SimDiT

HINT = ("HINT: change one input at a time and ask which stage should react. "
        "Then ask what the host clock can know about work on the device.")


def report(pixels=512, steps=50, guided=True, images=1):
    return generate(SimDevice(), SimDiT(pixels), steps, guided, images)


def test_totals_add_up_and_calls_are_counted():
    r = report()
    assert math.isclose(r.denoise_s + r.decode_s, r.total_s) and r.forward_calls == 50, \
        "HINT: the fix must keep the two stages summing to the total."


def test_stages_react_to_their_own_inputs():
    few, many = report(steps=20), report(steps=200)
    assert math.isclose(few.decode_s, many.decode_s, rel_tol=0.01), \
        f"decode {few.decode_s:.3f} s at 20 steps and {many.decode_s:.3f} s at 200. {HINT}"
    assert 9 < many.denoise_s / few.denoise_s < 11 and report(guided=False).denoise_s < 0.6 * report().denoise_s, \
        f"denoise time must follow steps x guidance. {HINT}"


def test_total_is_still_the_time_the_caller_waits():
    device = SimDevice()
    r = generate(device, SimDiT(512), 50, True)
    assert math.isclose(r.total_s, device.now()), "HINT: the total was right before. Keep it."
