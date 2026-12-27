"""Reference: the contract diff."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from contract import MelContract
from melspec import band_points, filterbank, log_mel


def field_diff(a: MelContract, b: MelContract) -> dict:
    left, right = asdict(a), asdict(b)
    for d in (left, right):
        if d["f_max"] is None:
            d["f_max"] = d["sample_rate"] / 2
    return {k: (left[k], right[k]) for k in left if left[k] != right[k]}


def band_diff(x: np.ndarray, a: MelContract, b: MelContract) -> dict:
    ma, mb = log_mel(x, a), log_mel(x, b)
    out = {"shape_a": ma.shape, "shape_b": mb.shape, "comparable": len(ma) == len(mb)}
    if not out["comparable"]:
        return out
    n = min(ma.shape[1], mb.shape[1])
    d = mb[:, :n] - ma[:, :n]
    offset = d.mean(axis=1)
    same_bins = a.n_fft == b.n_fft
    return {**out, "centre_ratio": band_points(b)[1:-1] / band_points(a)[1:-1],
            "filterbank_max_abs": float(np.abs(filterbank(b) - filterbank(a)).max()) if same_bins else None,
            "mean_abs": np.abs(d).mean(axis=1), "max_abs": np.abs(d).max(axis=1), "offset": offset,
            "residual": np.abs(d - offset[:, None]).mean(axis=1)}


def verdict(report: dict, tolerance: float) -> str:
    if report["shape_a"] != report["shape_b"]:
        return "shape"
    return "values" if report["max_abs"].max() > tolerance else "ok"
