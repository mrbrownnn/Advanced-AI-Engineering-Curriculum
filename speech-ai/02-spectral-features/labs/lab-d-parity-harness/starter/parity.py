"""Stage-wise parity between two frontends (Lessons 2.5-2.6). You write the TODOs.

Import your own window, pad, power_spectrogram (Lab A), filter_bank (Lab B), and
log_energy, DROP (Lab C). Matrices are [bins, frames]. Audio is 16 kHz.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STAGES = ("padded", "window", "power", "filters", "mel", "log", "output")


@dataclass(frozen=True)
class Contract:
    """Provided. Every field that this harness can vary. The defaults follow Whisper (Lesson 2.6)."""
    n_fft: int = 400
    hop: int = 160
    window: str = "hann_periodic"      # names from framing.window
    pad_mode: str = "reflect"          # "reflect" or "zeros"; framing is always centered
    trim_last: bool = True             # drop the last frame of the power spectrogram
    n_mels: int = 80
    mel_scale: str = "slaney"
    norm: str | None = "slaney"
    log_base: str = "log10"            # "log10" or "ln"
    relative_floor: bool = True        # floor at peak - 8
    affine: bool = True                # (x + 4) / 4


def run_stages(x: np.ndarray, c: Contract) -> dict:
    """Every intermediate array of the frontend, keyed by STAGES.

    padded   the audio after padding        window  the window weights
    power    after trim_last, if it is set  filters the mel matrix (fmin 0, fmax 8000)
    mel      filters @ power                log     after the absolute floor only
    output   after the relative floor and the affine map, each only if the contract asks
    """
    raise NotImplementedError("HINT: does the trimmed frame still take part in the peak? Look where it is cut.")


def stage_diffs(a: dict, b: dict) -> dict:
    """{stage: difference} for all STAGES. b is the reference.

    A shape mismatch is float("inf"). "log" and "output" use the maximum absolute
    difference. The linear stages use it divided by the largest absolute value in b
    (divided by 1 if b is all zero), because their scale depends on the audio level.
    """
    raise NotImplementedError("HINT: check the shape first; numpy may broadcast instead of failing.")


def first_divergent(diffs: dict, tolerance: float) -> str | None:
    """The earliest stage, in STAGES order, whose difference is above the tolerance, or None.

    A NaN difference counts as divergent.
    """
    raise NotImplementedError("HINT: the largest difference is often far behind the first one.")


def extract_batch(clips: list[np.ndarray], c: Contract, peak_over: str = "sample") -> np.ndarray:
    """Pad clips with zeros at the end to the longest one; return outputs [clips, bins, frames].

    peak_over "sample": the relative floor uses each clip's own peak
              "batch":  it uses the largest peak in the batch
    """
    raise NotImplementedError("HINT: you need the log stage of every clip before the last step.")


def mfcc(log_e: np.ndarray, n_mfcc: int, lifter: int = 0) -> np.ndarray:
    """First n_mfcc coefficients of the orthonormal DCT-II over the bins, [n_mfcc, frames].

    lifter 0 is off; otherwise use librosa's formula from Lesson 2.5. Write the cosine
    matrix yourself.
    """
    raise NotImplementedError("HINT: with all coefficients kept, the sum of squares per frame must not change.")
