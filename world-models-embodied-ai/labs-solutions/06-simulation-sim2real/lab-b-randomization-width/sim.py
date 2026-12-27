"""Provided. The task and its simulator: push a block along a table and stop it on a mark.

The table is one line. The policy sees a noisy position error and velocity every control
period and commands a force. The simulator adds dry (Coulomb) friction, a force limit,
and a delay between command and force. It is a toy, so transfer here is sim-to-sim.

Parameters xi, one value per episode:
    friction   coefficient mu
    mass       kg
    latency    delay from command to force, in control periods (0.02 s each)
    noise      scale of the sensor noise; 1.0 is 5 mm and 0.05 m/s standard deviation
    force      force limit of the motor, N
"""
from __future__ import annotations

import numpy as np

G, CONTROL_PERIOD, DT = 9.81, 0.02, 0.005
SUBSTEPS, STEPS = 4, 100                       # physics steps per action, actions per episode (2 s)
NAMES = ("friction", "mass", "latency", "noise", "force")
NOMINAL = {"friction": 0.3, "mass": 1.0, "latency": 0, "noise": 0.0, "force": 20.0}
PSEUDO_REAL = {"friction": 0.45, "mass": 1.3, "latency": 2, "noise": 1.0, "force": 20.0}
TOLERANCE, HOLD = 0.02, 15                     # metres; the last 15 control periods (0.3 s) must hold


def command(gains, error, velocity, last):
    """The policy. gains [..., 4] = log10 kp, log10 kd, breakaway push (N), weight of the last command."""
    kp, kd = 10 ** gains[..., 0], 10 ** gains[..., 1]
    return kp * error - kd * velocity + gains[..., 2] * np.tanh(error / 0.01) - gains[..., 3] * last


def rollout(gains, params, seed: int) -> dict:
    """Run every one of P policies on every one of E episodes.

    gains is [P, 4]; params maps each name in NAMES to an array [E]. Goals and sensor
    noise come from `seed` and are the same for all P policies. Returns arrays [P, E]:
        success     bool: within TOLERANCE of the mark during the whole last 0.3 s
        ret         return: success minus the mean distance to the mark, relative to the start distance
        peak_speed  m/s
        swings      number of times the block changes direction
    """
    gains = np.atleast_2d(np.asarray(gains, float))[:, None, :]
    p = {k: np.asarray(params[k], float) for k in NAMES}
    shape = (len(gains), len(p["mass"]))
    rng = np.random.default_rng(seed)
    goal = rng.uniform(0.3, 0.7, shape[1])
    delay = np.rint(p["latency"] * SUBSTEPS).astype(int)
    x, v, last = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    sent = np.zeros((STEPS, *shape))
    column = np.arange(shape[1])
    grip = p["friction"] * G * DT
    ok, dist, peak, swings = np.ones(shape, bool), np.zeros(shape), np.zeros(shape), np.zeros(shape, int)
    direction = np.zeros(shape)
    for t in range(STEPS):
        error = goal - x + p["noise"] * 0.005 * rng.normal(size=shape[1])
        speed = v + p["noise"] * 0.05 * rng.normal(size=shape[1])
        last = np.clip(command(gains, error, speed, last), -p["force"], p["force"])
        sent[t] = last
        for s in range(SUBSTEPS):
            index = (t * SUBSTEPS + s - delay) // SUBSTEPS          # which command reaches the motor now
            force = np.where(index >= 0, sent[np.maximum(index, 0), :, column].T, 0.0)
            v = v + force / p["mass"] * DT
            v = np.sign(v) * np.maximum(np.abs(v) - grip, 0.0)      # friction stops the block, never reverses it
            x = x + v * DT
        now = np.sign(v)
        swings += (now * direction) < 0
        direction = np.where(now != 0, now, direction)
        dist += np.abs(goal - x) / goal
        peak = np.maximum(peak, np.abs(v))
        if t >= STEPS - HOLD:
            ok &= np.abs(goal - x) < TOLERANCE
    return {"success": ok, "ret": ok - dist / STEPS, "peak_speed": peak, "swings": swings}


def fixed(config: dict, n: int) -> dict:
    """The same parameters for n episodes."""
    return {k: np.full(n, float(config[k])) for k in NAMES}


def identification_log(config: dict, seed: int, steps: int = 400):
    """Provided "robot" log: random held pushes. Returns (commands [N], velocities [m/s]).

    velocities[t] is the measured velocity just before commands[t] is sent, so it has one
    more entry than commands. The motor applies commands late, as the config says.
    """
    rng = np.random.default_rng(seed)
    u = np.repeat(rng.uniform(-15, 15, steps // 5), 5)
    delay, v, speeds = int(config["latency"]), 0.0, [0.0]
    for t in range(steps):
        f = np.clip(u[t - delay], -config["force"], config["force"]) if t >= delay else 0.0
        for _ in range(SUBSTEPS):
            v += f / config["mass"] * DT
            v = np.sign(v) * max(abs(v) - config["friction"] * G * DT, 0.0)
        speeds.append(v)
    return u, np.array(speeds) + config["noise"] * 0.05 * rng.normal(size=steps + 1)
