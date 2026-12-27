"""Provided. Simulated listeners. The true quality of a system is known, so intervals can be checked.

ACR rating = quality + item effect + listener bias + noise, rounded and clipped to 1..5. The item
effect and the listener bias are shared by many ratings, which are therefore not independent.
"""
from __future__ import annotations

import numpy as np

ITEM_SD, LISTENER_SD, NOISE_SD = 0.30, 0.45, 0.60          # assumptions, on the 1..5 scale


def acr_panel(quality, listeners: int, items: int, seed) -> np.ndarray:
    """Ratings [systems, listeners, items]; every listener rates every item of every system."""
    rng = np.random.default_rng(seed)
    q = np.asarray(quality, float)[:, None, None]
    item = rng.normal(0, ITEM_SD, (len(q), 1, items))
    bias = rng.normal(0, LISTENER_SD, (1, listeners, 1))
    return np.clip(np.rint(q + item + bias + rng.normal(0, NOISE_SD, (len(q), listeners, items))), 1, 5)


def population_mos(quality) -> np.ndarray:
    """The MOS that an unlimited panel would give, after rounding and clipping."""
    z = np.random.default_rng(99).normal(0, np.sqrt(ITEM_SD**2 + LISTENER_SD**2 + NOISE_SD**2), 1_000_000)
    return np.array([np.clip(np.rint(q + z), 1, 5).mean() for q in quality])


def mushra_panel(quality, assessors: int, items: int, careless: int, seed) -> dict[str, np.ndarray]:
    """Scores 0..100, each [assessors, items], for the hidden reference "ref", the 7 kHz anchor "mid",
    the 3.5 kHz anchor "low", and systems "0", "1", ... with the given quality (0..100).

    A careful assessor recognises the hidden reference and puts it near the top of the scale. For
    the other signals each assessor has an own bias. The LAST `careless` assessors move every
    slider at random.
    """
    rng = np.random.default_rng(seed)
    means = {"ref": 98, "mid": 60, "low": 25, **{str(i): q for i, q in enumerate(quality)}}
    out = {}
    for name, m in means.items():
        bias, noise = (0, 3) if name == "ref" else (5, 9)
        x = m + rng.normal(0, bias, (assessors, 1)) + rng.normal(0, noise, (assessors, items))
        x[assessors - careless:] = rng.uniform(0, 100, (careless, items))
        out[name] = np.clip(x, 0, 100)
    return out
