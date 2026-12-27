"""Lab B experiment 1: measure the actuator channel from outside, as you would on a robot.

Drives bugged_actuator.ActuatorChannel with a 2 Hz sine and compares the measured phase
lag with the lag that its own log implies. Deterministic.

    python experiments/run_delay_audit.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_actuator import ActuatorChannel  # noqa: E402
from evidence import phase_lag_deg  # noqa: E402

FREQUENCY, PERIOD, CYCLES = 2.0, 0.02, 10


def phase(signal, dt):
    """Phase in degrees of the FREQUENCY component."""
    t = np.arange(len(signal)) * dt
    s, c = np.sin(2 * np.pi * FREQUENCY * t), np.cos(2 * np.pi * FREQUENCY * t)
    return np.degrees(np.arctan2(signal @ c, signal @ s))


rows = []
for substeps in (1, 4, 10):
    for delay in (0, 1, 2, 3):
        channel, dt = ActuatorChannel(delay, PERIOD, substeps, 20.0), PERIOD / substeps
        steps = round((CYCLES + 1) / FREQUENCY / PERIOD)
        held, force = [], []
        for t in range(steps):
            u = 10 * np.sin(2 * np.pi * FREQUENCY * t * PERIOD)
            channel.command(u)
            held += [u] * substeps
            force += [channel.tick() for _ in range(substeps)]
        skip = round(1 / FREQUENCY / dt)                     # drop the first cycle
        lag = phase(np.array(held[skip:]), dt) - phase(np.array(force[skip:]), dt)
        logged = channel.report()["delay_ms"]
        rows.append({"substeps": substeps, "logged_delay_ms": logged, "expected_lag_deg": phase_lag_deg(FREQUENCY, logged / 1e3),
                     "measured_lag_deg": float(lag), "measured_delay_ms": float(lag / 360 / FREQUENCY * 1e3)})
        print("substeps {substeps:2d}  logged {logged_delay_ms:5.1f} ms -> {expected_lag_deg:5.1f} deg   "
              "measured {measured_lag_deg:5.1f} deg = {measured_delay_ms:5.1f} ms".format(**rows[-1]))
path = labkit.write_run(LAB, "delay-audit", rows, {
    "question": "Does the actuator channel apply the delay that it logs?",
    "workload": {"configuration": f"{FREQUENCY} Hz sine, {CYCLES} cycles, control period {PERIOD} s"},
    "aggregated_metrics": {"largest_error_deg": max(abs(r["measured_lag_deg"] - r["expected_lag_deg"]) for r in rows)}})
print(f"wrote {len(rows)} rows to {path}")
