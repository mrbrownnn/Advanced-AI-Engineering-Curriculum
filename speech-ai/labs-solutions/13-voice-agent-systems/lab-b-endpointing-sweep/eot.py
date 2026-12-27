"""A learned end-of-turn policy and a fair comparison with a fixed timeout. You write the TODOs."""
from __future__ import annotations

import numpy as np
from traffic import WINDOW_MS


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-2, steps: int = 30) -> np.ndarray:
    """Newton's method. Returns weights, bias last. Provided."""
    x = np.column_stack([x, np.ones(len(x))])
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        hessian = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w))
        w -= np.linalg.solve(hessian, x.T @ (p - y) + l2 * w)
    return w


def predict(w: np.ndarray, x) -> np.ndarray:
    """P(turn end) for each row of cues. Provided."""
    x = np.atleast_2d(x)
    return 1 / (1 + np.exp(-(x @ w[:-1] + w[-1])))


def align_cues(segs, turn) -> list[int]:
    """For each detected segment, the index of the true silence onset that it ended at.

    The VAD can merge or split speech, so detected segments and true intervals differ. Use the
    last true interval that STARTED before the detected segment ended (index 0 if none did). Provided.
    """
    return [max(0, sum(a < s.end for a, _ in turn.spoken) - 1) for s in segs]


def two_speed_delays(probabilities, threshold: float, fast_ms: float, slow_ms: float) -> list[float]:
    """Wait fast_ms where P(turn end) >= threshold, and slow_ms elsewhere."""
    return [fast_ms if p >= threshold else slow_ms for p in probabilities]


def threshold_for_share(final_probabilities, share: float) -> float:
    """The highest threshold that gives at least `share` of REAL turn ends the fast delay.

    Fit it on training turns. Example: probabilities 0.9, 0.7, 0.4, 0.2 and share 0.5 give 0.7.
    """
    ordered = sorted(final_probabilities, reverse=True)
    return ordered[max(1, int(np.ceil(share * len(ordered) - 1e-9))) - 1]


def matched_fixed_delay(t_eots, statistic: str, params) -> float:
    """The fixed delay whose t_eot equals the "median", "mean" or "p95" of another policy.

    A fixed policy on a clean turn end always takes the VAD stop debounce plus its delay.
    Never below 0.
    """
    value = {"median": np.median, "mean": np.mean, "p95": lambda v: np.percentile(v, 95)}[statistic](t_eots)
    return max(0.0, float(value) - params.stop_windows * WINDOW_MS)
