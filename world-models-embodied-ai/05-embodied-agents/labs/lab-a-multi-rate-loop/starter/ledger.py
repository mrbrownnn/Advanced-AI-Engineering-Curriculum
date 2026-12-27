"""Turn one run into the dependent variables of the lab. You write the TODOs."""
from __future__ import annotations


def summarize(commands, errors, action_hz: float) -> dict:
    """commands: Command objects, one per action period, in order. errors: metres.

    Return a dict with these keys:
      age_mean_s, age_p99_s, age_max_s  over commands that move the robot ("run" and
                                        "hold"); nan if there are none. p99 uses NumPy's
                                        default linear interpolation.
      gap_s            seconds without a new action to play ("none" or "hold")
      stopped_s        seconds in "stop"
      watchdog_stops   number of separate stops, not of stopped periods
      rms_error_m      root mean square of errors
    """
    raise NotImplementedError("HINT: a stop that lasts 40 periods is one event. Count where it begins.")


def fit_line(x, y) -> tuple[float, float, float]:
    """Least squares y = slope * x + intercept. Return (slope, intercept, R^2)."""
    raise NotImplementedError("HINT: R^2 is 1 minus residual variance over the variance of y.")
