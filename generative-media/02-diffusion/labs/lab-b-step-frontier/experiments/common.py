"""Helper for both experiments: paired seeds and a distance per seed."""
import time

import numpy as np

from distance import sliced_wasserstein
from samplers import sample, timesteps
from toy import DATA

POINTS = 2000


def start_noise(seed):
    return np.random.default_rng((7, seed)).standard_normal((POINTS, 2))


def reference(seed):
    return DATA.sample(POINTS, np.random.default_rng((8, seed)))


def run_cell(predict, kind, abar, n, eta, spacing, seeds, start=start_noise):
    """One setting over all seeds. Seed s always gets the same starting noise and the same data."""
    steps, dist, spread, near, seconds = timesteps(len(abar), n, spacing), [], [], [], []
    for s in seeds:
        z, t0 = start(s), time.perf_counter()
        x, nfe = sample(predict, kind, abar, steps, eta, z, np.random.default_rng((9, s)))
        seconds.append(time.perf_counter() - t0)
        dist.append(sliced_wasserstein(x, reference(s)))
        spread.append(float(x.std(axis=0).mean()))
        near.append(DATA.near_mode(x))
    return {"steps": n, "eta": eta, "spacing": spacing, "nfe": nfe, "first_timesteps": steps[:3],
            "distance": dist, "spread": spread, "near_mode": near, "wall_ms_per_batch": [1e3 * t for t in seconds]}
