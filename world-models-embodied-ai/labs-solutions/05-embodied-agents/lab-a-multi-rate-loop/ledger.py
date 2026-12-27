"""Turn one run into the dependent variables of the lab."""
from __future__ import annotations

import math

import numpy as np


def summarize(commands, errors, action_hz: float) -> dict:
    period = 1 / action_hz
    status = [c.status for c in commands]
    moving = [c.age_s for c in commands if c.status in ("run", "hold")]
    stops = sum(1 for i, s in enumerate(status) if s == "stop" and (i == 0 or status[i - 1] != "stop"))
    return {
        "age_mean_s": float(np.mean(moving)) if moving else math.nan,
        "age_p99_s": float(np.percentile(moving, 99)) if moving else math.nan,
        "age_max_s": float(max(moving)) if moving else math.nan,
        "gap_s": period * sum(s in ("none", "hold") for s in status),
        "stopped_s": period * status.count("stop"),
        "watchdog_stops": stops,
        "rms_error_m": float(np.sqrt(np.mean(np.square(errors)))),
    }


def fit_line(x, y) -> tuple[float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    return float(slope), float(intercept), float(1 - residual.var() / y.var())
