"""BREAK: starter/bugged_actuator.py runs, clips correctly, and logs the settings it was given.

Measure it, find the cause, and fix it in place.
"""
import pytest

from bugged_actuator import ActuatorChannel

HINT = ("HINT: compare what report() says with what you can observe from outside. Which quantity in Lesson "
        "WM6.2 would you measure on a robot before touching friction?")


def run(channel, commands):
    out = []
    for u in commands:
        channel.command(u)
        out += [channel.tick() for _ in range(channel.substeps)]
    return out


@pytest.mark.parametrize("substeps", [1, 4, 10])
@pytest.mark.parametrize("delay", [0, 1, 2, 3])
def test_channel_does_what_its_log_says(delay, substeps):
    channel = ActuatorChannel(delay, 0.02, substeps, 20.0)
    commands = [5.0, -3.0, 30.0, 0.0, 7.0, 1.0, 2.0]
    clipped = [0.0] * delay + [5.0, -3.0, 20.0, 0.0, 7.0, 1.0, 2.0]
    want = [u for u in clipped[: len(commands)] for _ in range(substeps)]
    for attempt in ("first", "after reset"):
        assert run(channel, commands) == want, f"delay {delay}, {substeps} physics steps, {attempt} episode. {HINT}"
        channel.reset()


def test_log_is_unchanged():
    assert ActuatorChannel(2, 0.02, 4, 20.0).report() == {
        "delay_periods": 2, "delay_ms": 40.0, "physics_dt_ms": 5.0, "force_limit": 20.0}, \
        "HINT: the setting is right. Make the channel honour it, do not change the log."
