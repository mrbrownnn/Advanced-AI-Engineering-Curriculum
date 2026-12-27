"""Helper for both experiments: measure a batch of samples as independent replicates."""
import numpy as np

from distance import sliced_wasserstein
from toy import DATA

POINTS, REPLICATES = 2000, 3
N = POINTS * REPLICATES
REFERENCE = DATA.sample(N, np.random.default_rng(100)).reshape(REPLICATES, POINTS, 2)
TRUE_MEAN = DATA.weights @ DATA.centers
TRUE_STD = np.sqrt(DATA.weights @ (DATA.centers - TRUE_MEAN) ** 2 + DATA.sigma ** 2)


def replicate(chain):
    """Stack REPLICATES independent runs of chain(POINTS, rng). Small batches also run faster on CPU."""
    return np.concatenate([chain(POINTS, np.random.default_rng((1, r))) for r in range(REPLICATES)])


def measure(x):
    """Distance, location and spread errors, each as mean and sd over replicates."""
    parts = x.reshape(REPLICATES, POINTS, 2)
    swd = np.array([sliced_wasserstein(p, r) for p, r in zip(parts, REFERENCE)])
    location, spread = parts.mean(axis=1) - TRUE_MEAN, parts.std(axis=1) / TRUE_STD
    return {"distance": float(swd.mean()), "distance_sd": float(swd.std(ddof=1)),
            "location_error": location.mean(axis=0).tolist(), "location_error_sd": location.std(axis=0, ddof=1).tolist(),
            "spread_ratio": spread.mean(axis=0).tolist(), "spread_ratio_sd": spread.std(axis=0, ddof=1).tolist(),
            "near_mode": DATA.near_mode(x)}


def show(name, m):
    pair = lambda v: "(" + ", ".join(f"{e:+.3g}" for e in v) + ")"
    print(f"{name:40s} distance {m['distance']:9.3g} +- {m['distance_sd']:.2g}  location error {pair(m['location_error'])}  "
          f"spread ratio {pair(m['spread_ratio'])}  near a mode {m['near_mode']:.2f}", flush=True)


def baselines():
    """What the distance reads when nothing is wrong, and when only mean and spread are right."""
    rng = np.random.default_rng(200)
    blob = rng.multivariate_normal(TRUE_MEAN, np.cov(DATA.sample(200_000, rng).T), N)
    return {"fresh data (noise floor)": measure(DATA.sample(N, rng)), "one Gaussian, same mean and covariance": measure(blob)}
