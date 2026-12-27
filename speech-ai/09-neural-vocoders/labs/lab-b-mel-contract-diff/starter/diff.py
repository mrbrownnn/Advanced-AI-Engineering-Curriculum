"""The contract diff: fields first, then filterbanks, then values. You write the TODOs."""
from __future__ import annotations

import numpy as np

from contract import MelContract


def field_diff(a: MelContract, b: MelContract) -> dict:
    """{field: (value in a, value in b)} for the fields that differ in MEANING.

    f_max=None and f_max=sample_rate / 2 mean the same thing. Report resolved values for f_max.
    """
    raise NotImplementedError("HINT: resolve the implicit default before you compare.")


def band_diff(x: np.ndarray, a: MelContract, b: MelContract) -> dict:
    """Compare the two extractors on one waveform.

    Keys:
      shape_a, shape_b    log-mel shapes
      comparable          True when the band counts agree. Otherwise only these three keys are returned.
      centre_ratio        [n_mels] band centre in b / band centre in a
      filterbank_max_abs  largest absolute difference between the two matrices; None when n_fft differs
      mean_abs, max_abs   [n_mels] nats, over the frames both have (from the start)
      offset              [n_mels] mean of (b - a), nats
      residual            [n_mels] mean |b - a - offset|: what a constant per band cannot repair
    """
    raise NotImplementedError("HINT: frame counts may differ by one. Report it in the shapes and compare the rest.")


def verdict(report: dict, tolerance: float) -> str:
    """CI gate: "shape", "values" or "ok", checked in that order.

    "shape" when any dimension differs. "values" when any band's max_abs exceeds tolerance (nats).
    """
    raise NotImplementedError("HINT: a mean over bands can hide one bad band.")
