"""Reference: frame errors by overlap depth (Lessons 7.5 and 7.7)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def frame_errors(ref, hyp):
    ref, hyp = np.asarray(ref, bool), np.asarray(hyp, bool)
    correct = np.zeros(ref.shape[:2], int)
    for i, (r, h) in enumerate(zip(ref, hyp)):
        rows, cols = linear_sum_assignment(-(r.T.astype(int) @ h))
        correct[i] = (r[:, rows] & h[:, cols]).sum(1)
    n_ref, n_hyp = ref.sum(2), hyp.sum(2)
    return {"miss": np.maximum(0, n_ref - n_hyp), "fa": np.maximum(0, n_hyp - n_ref),
            "confusion": np.minimum(n_ref, n_hyp) - correct, "depth": n_ref}


def der(errors, frames=None):
    use = np.ones(errors["depth"].shape, bool) if frames is None else frames
    return float(sum(errors[k][use].sum() for k in ("miss", "fa", "confusion")) / errors["depth"][use].sum())


def miss_floor(depth, m):
    return int(np.maximum(0, np.asarray(depth) - m).sum())
