"""Provided. Recipes as data, and a tiny real training loop that uses them.

A recipe is more than a format name. Each entry says which format, how the scale is chosen, and
what stays in high precision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from formats import BF16, E2M1, E4M3, Format, quantize
from scaling import DelayedScale, fake_quant, hadamard, quant_mx, quant_two_level, scale_for, zeroed_rate


@dataclass(frozen=True)
class Recipe:
    fmt: Format | None = None               # None: BF16 without a scale, the reference
    scaling: str = "current"                # current, delayed, mx (32), two_level (16)
    history: int = 16                       # delayed only
    rotate: bool = False                    # mix blocks of 16 with a Hadamard matrix first
    stochastic: bool = False                # stochastic rounding of gradients
    head_island: bool = True                # the output layer stays in BF16
    master: Format | None = None            # None: float64 master weights
    accumulator: Format | None = None       # None: float64 gradient accumulation


RECIPES = {
    "BF16 reference": Recipe(),
    "E4M3 delayed": Recipe(E4M3, "delayed"),
    "E4M3 current": Recipe(E4M3, "current"),
    "E4M3 MX blocks of 32": Recipe(E4M3, "mx"),
    "E2M1 current": Recipe(E2M1, "current"),
    "E2M1 two-level blocks of 16": Recipe(E2M1, "two_level", stochastic=True),
    "E2M1 two-level + rotation": Recipe(E2M1, "two_level", rotate=True, stochastic=True),
}


class Quantizer:
    """Applies one recipe to named tensors. Blocks run along the last axis."""

    def __init__(self, recipe: Recipe, seed: int = 0):
        self.r, self.rng, self.delayed = recipe, np.random.default_rng(seed), {}
        self.zeroed: dict[str, float] = {}

    def __call__(self, name: str, x: np.ndarray, gradient: bool = False) -> np.ndarray:
        r = self.r
        if r.fmt is None:
            return quantize(x, BF16)
        rng = self.rng if gradient and r.stochastic else None
        y = (x.reshape(*x.shape[:-1], -1, 16) @ hadamard(16)).reshape(x.shape) if r.rotate else x
        if r.scaling == "delayed":
            out = self.delayed.setdefault(name, DelayedScale(r.fmt, r.history)).step(y)[0]
        elif r.scaling == "current":
            out = fake_quant(y, scale_for(float(np.abs(y).max()), r.fmt), r.fmt, rng)
        else:
            out = {"mx": quant_mx, "two_level": quant_two_level}[r.scaling](y, r.fmt, rng=rng)
        self.zeroed[name] = zeroed_rate(y, out)
        return (out.reshape(*x.shape[:-1], -1, 16) @ hadamard(16)).reshape(x.shape) if r.rotate else out


D, HIDDEN, BATCH, JUNK = 64, 64, 64, 5


def train(recipe: Recipe, steps: int, growth: float = 0.0, lr: float = 0.05, seed: int = 0, every: int = 25) -> list[dict]:
    """Really train a two-layer ReLU network on a synthetic regression task.

    Input feature JUNK carries no information, and its weights are held at zero. Its size is
    4 * exp(growth * step). So the BF16 run cannot notice it, and it can only do harm through
    a scale that it shares with useful values. That drift is ASSUMED, not discovered.
    Returns one row per `every` steps with the held-out loss (computed with quantized weights).
    """
    rng = np.random.default_rng(seed)
    teacher = np.random.default_rng(100).normal(size=(D, 8)) / 8
    mix = np.random.default_rng(101).normal(size=8)

    def batch(r, n, amplitude):
        x = r.normal(size=(n, D))
        x[:, JUNK] = 0
        y = np.maximum(x @ teacher, 0) @ mix
        x[:, JUNK] = amplitude * r.choice([-1.0, 1.0], n)
        return x, y[:, None]

    w1, w2 = rng.normal(size=(D, HIDDEN)) / 8, rng.normal(size=(HIDDEN, 1)) / 8
    w1[JUNK] = 0
    q = Quantizer(recipe, seed)
    head = Quantizer(Recipe()) if recipe.head_island else q
    held = np.random.default_rng(7)
    rows, recent = [], []

    def forward(x, qx):
        hidden = np.maximum(qx @ q("w1", w1.T).T, 0)
        return hidden, head("hidden", hidden), head("w2", w2.T).T

    for step in range(steps + 1):
        amplitude = 4 * np.exp(growth * step)
        x, y = batch(rng, BATCH, amplitude)
        qx = q("x", x)
        recent.append(q.zeroed.get("x", 0.0))
        hidden, qh, qw2 = forward(x, qx)
        error = qh @ qw2 - y
        if step % every == 0:
            vx, vy = batch(held, 512, amplitude)
            _, vh, vw = forward(vx, q("held", vx))
            rows.append({"step": step, "loss": float(np.mean((vh @ vw - vy) ** 2)), "zeroed_x": float(np.mean(recent))})
            recent = []
            if not rows[-1]["loss"] < 1e6:      # diverged; the last row shows it
                break
        g_out = head("g_out", 2 * error.T / BATCH, gradient=True).T
        g_hidden = q("g_hidden", (g_out @ qw2.T) * (hidden > 0), gradient=True)
        g1, g2 = qx.T @ g_hidden, qh.T @ g_out
        g1[JUNK] = 0
        if recipe.accumulator is not None:      # 16 microbatches added one by one
            g1 = np.zeros_like(g1)
            for i in range(16):
                g1 = quantize(g1 + qx[i::16].T @ g_hidden[i::16], recipe.accumulator)
            g1[JUNK] = 0
        w1, w2 = w1 - lr * g1, w2 - lr * g2
        if recipe.master is not None:
            w1, w2 = quantize(w1, recipe.master), quantize(w2, recipe.master)
    return rows
