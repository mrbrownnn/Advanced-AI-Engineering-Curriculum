"""Provided. A batched stack-of-blocks scene, a small fixed policy network, and a hopper.

Everything steps through your contact.substep. The physics is a 1-D penalty-contact toy,
not a robot simulator. Wall-clock times taken on it are real, but only for this code.
"""
from __future__ import annotations

import numpy as np

from contact import G, contact_forces, substep


def rest_heights(masses, k: float) -> np.ndarray:
    """[B] heights of the stack at rest: each contact carries the weight above it."""
    load = np.cumsum(np.asarray(masses, float)[::-1])[::-1] * G
    return -np.cumsum(load / k)


def energy(z, v, masses, k: float) -> np.ndarray:
    """[N] kinetic + gravitational + contact-spring energy in J."""
    pen = -contact_gap(z)
    return (0.5 * masses * v**2 + masses * G * z + 0.5 * k * np.maximum(pen, 0.0) ** 2).sum(axis=1)


def contact_gap(z):
    gap = z.copy()
    gap[:, 1:] -= z[:, :-1]
    return gap


class Scene:
    """N stacks with a push on the top block. An episode lasts `horizon` policy steps."""

    def __init__(self, n_envs, masses=(0.1, 0.1, 0.1), k=1e4, c=2.0, dt=0.0025, control_period=0.02,
                 horizon=50, seed=0):
        self.n, self.masses, self.k, self.c, self.dt = n_envs, np.asarray(masses, float), k, c, dt
        self.substeps = round(control_period / dt)
        self.horizon, self.rng = horizon, np.random.default_rng(seed)
        self.z = np.empty((n_envs, len(masses)))
        self.v = np.empty_like(self.z)
        self.age = np.zeros(n_envs, int)
        self._reset(np.ones(n_envs, bool))
        self.age[:] = self.rng.integers(horizon, size=n_envs)      # spread the resets over time

    def _reset(self, mask):
        count = int(mask.sum())
        if count:
            self.z[mask] = rest_heights(self.masses, self.k) + self.rng.uniform(0, 0.02, (count, 1))
            self.v[mask] = 0.0
            self.age[mask] = 0

    def observe(self):
        return np.concatenate([self.z * 50, self.v], axis=1)

    def physics(self, action):
        push = np.zeros_like(self.z)
        push[:, -1] = action
        for _ in range(self.substeps):
            self.z, self.v = substep(self.z, self.v, self.dt, self.masses, self.k, self.c, push)

    def reset_done(self):
        self.age += 1
        self._reset(self.age >= self.horizon)


class Policy:
    """Fixed random two-layer network. It is here to cost what a small policy costs."""

    def __init__(self, n_obs, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        self.w1, self.w2 = rng.normal(0, 0.3, (n_obs, hidden)), rng.normal(0, 0.1, hidden)

    def __call__(self, obs):
        return np.tanh(np.tanh(obs @ self.w1) @ self.w2)


def rest_test(dt, masses, k, c=0.0, kick=1e-8, steps=4000):
    """Peak energy above rest, divided by its starting value, for a resting stack moved by `kick` metres.

    The kick is far smaller than the contact compression, so every contact stays closed
    until the motion has already grown a lot. Stops early once the ratio passes 1e8.
    """
    masses = np.asarray(masses, float)
    z0 = rest_heights(masses, k)[None]
    z, v = z0 + kick * np.where(np.arange(len(masses)) % 2, -1.0, 1.0), np.zeros_like(z0)

    def excess():
        pen = contact_gap(z - z0)
        return float((0.5 * masses * v**2 + 0.5 * k * pen**2).sum())

    start = peak = excess()
    for _ in range(steps):
        z, v = substep(z, v, dt, masses, k, c)
        peak = max(peak, excess())
        if peak > 1e8 * start:
            break
    return peak / start


# --- one-block hopper, used to ask whether a policy exploits the integrator ---

HOP = {"mass": 0.1, "k": 1e4, "c": 6.0, "max_push": 3.0, "control_period": 0.02, "drop": 0.05}


def hop(gains, dt, seconds=1.0):
    """Roll out P hoppers, gains [P, 3]. The push acts only during ground contact.

    push = max_push * tanh(g0 + g1 * speed + g2 * penetration / 1 mm), held for one control
    period. Returns arrays [P]: height = highest point in the second half of the episode
    (m), and the terms of the energy audit in J: e_start, e_end, work, loss.
    """
    h, m = HOP, np.array([HOP["mass"]])
    gains = np.atleast_2d(np.asarray(gains, float))
    z, v = np.full((len(gains), 1), h["drop"]), np.zeros((len(gains), 1))
    out = {"e_start": energy(z, v, m, h["k"]), "work": np.zeros(len(gains)), "loss": np.zeros(len(gains)),
           "height": np.zeros(len(gains))}
    periods, sub = round(seconds / h["control_period"]), round(h["control_period"] / dt)
    for t in range(periods):
        u = h["max_push"] * np.tanh(gains[:, :1] + gains[:, 1:2] * v + gains[:, 2:] * np.maximum(-z, 0) * 1e3)
        for _ in range(sub):
            touching = z < 0
            damp = np.where(touching, contact_forces(z, v, h["k"], h["c"])
                            - contact_forces(z, v, h["k"], 0.0), 0.0)
            push = np.where(touching, u, 0.0)
            z, new_v = substep(z, v, dt, m, h["k"], h["c"], push)
            mid = 0.5 * (v + new_v) * dt
            out["work"] += (push * mid)[:, 0]
            out["loss"] -= (damp * mid)[:, 0]
            v = new_v
            if 2 * t >= periods:
                out["height"] = np.maximum(out["height"], z[:, 0])
    out["e_end"] = energy(z, v, m, h["k"])
    return out


def train_hopper(dt, seed, generations=12, population=48, elite=8):
    """Cross-entropy search in the simulator with step dt. Returns the best gains it ever saw.

    "No push at all" is in the first population, so training can never do worse than that.
    """
    rng = np.random.default_rng(seed)
    mean, std = np.zeros(3), np.full(3, 2.0)
    best_height, best_gains = -np.inf, mean
    for generation in range(generations):
        pop = rng.normal(mean, std, (population, 3))
        if generation == 0:
            pop[0] = 0.0
        height = hop(pop, dt)["height"]
        order = np.argsort(-height)
        if height[order[0]] > best_height:
            best_height, best_gains = height[order[0]], pop[order[0]]
        mean, std = pop[order[:elite]].mean(axis=0), pop[order[:elite]].std(axis=0) + 0.05
    return best_gains
