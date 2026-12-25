"""Lab C BREAK: requirements on starter/bugged_holdout.py. Red until you repair it."""
import numpy as np

from bugged_holdout import holdout_accuracy


def table(seed, signal):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], 50)
    X = rng.normal(size=(100, 800))
    X[:, :5] += signal * y[:, None]
    return X, y


def test_reported_accuracy_is_honest():
    acc = np.mean([holdout_accuracy(*table(s, 0.0), seed=s) for s in range(30)])
    assert 0.44 < acc < 0.56, \
        f"mean accuracy {acc:.2f} on labels that no column can predict. HINT: what did each step see before the split?"


def test_real_signal_is_still_found():
    acc = np.mean([holdout_accuracy(*table(s, 2.0), seed=s) for s in range(10)])
    assert acc > 0.9, f"mean accuracy {acc:.2f} with five strong columns. HINT: repair the evaluation, keep the screening."
