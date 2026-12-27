"""Aliasing, a windowed-sinc resampler, and a downmix rule (Lessons 1.1, 1.3, 1.4). You write the TODOs.

Rates and frequencies are in Hz. Waveforms are float arrays of shape [samples].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Preset:
    """The parameters that a library hides behind its default."""
    zeros: float        # W: zero crossings of the sinc on each side
    rolloff: float      # rho: cutoff as a fraction of the lower Nyquist frequency
    window: str         # "hann" or "kaiser"
    beta: float = 0.0   # Kaiser shape


# Models of the pinned defaults in Lesson 1.3, NOT the libraries themselves.
PRESETS = {
    "torchaudio hann": Preset(6, 0.99, "hann"),
    # beta is not quoted in the README: verify it at the pinned commit.
    "torchaudio kaiser": Preset(6, 0.99, "kaiser", 14.7697),
    "kaiser_best": Preset(50, 0.917347, "kaiser", 12.9846),
    # beta estimated from 93 dB with Kaiser's rule 0.1102 (A - 8.7): verify it at the pinned commit.
    "kaiser_fast": Preset(24, 0.868212, "kaiser", 9.29),
    # filter_size 32 is the whole filter, so 16 zero crossings per side.
    "swr": Preset(16, 0.97, "kaiser", 9.0),
}


@dataclass(frozen=True)
class Plan:
    orig: int           # o, input rate / gcd
    new: int            # n, output rate / gcd
    width: int          # w, half-width in input samples
    taps: int           # 2 w + o
    cutoff_hz: float    # f_c


def alias_frequency(f: float, fs: float) -> float:
    """Apparent frequency in [0, fs/2] of a tone of frequency f >= 0 sampled at fs."""
    raise NotImplementedError("HINT: which multiple of fs is nearest to f? (Lesson 1.1, step 4)")


def kernel_plan(fin: int, fout: int, preset: Preset) -> Plan:
    """The five quantities of Lesson 1.3 for this conversion."""
    raise NotImplementedError("HINT: reduce by the gcd first. The cutoff is a fraction of the lower Nyquist "
                              "frequency.")


def phase_kernels(plan: Plan, preset: Preset) -> np.ndarray:
    """Array [new, taps]: one FIR filter per output phase.

    Filter p computes the output sample at input position p * orig / new. Its tap k weights
    input sample k - width. So the distance between them is d = (k - width) - p * orig / new,
    in input samples. With the cutoff r = rolloff * min(orig, new) / orig, as a fraction of the
    input Nyquist frequency:

        weight = r * sinc(u) * window(u),   u = r * d,   sinc(u) = sin(pi u) / (pi u)

    and zero where |u| > zeros. Windows, with v = u / zeros:
        "hann":   cos(pi v / 2) ** 2
        "kaiser": I0(beta sqrt(1 - v^2)) / I0(beta)      (np.i0)
    """
    raise NotImplementedError("HINT: build the array of distances d with shape [new, taps] first, then u, then the "
                              "window.")


def resample(x: np.ndarray, fin: int, fout: int, preset: Preset) -> np.ndarray:
    """Resample x. The output has ceil(len(x) * new / orig) samples and no delay.

    Samples outside x are zero. If fin == fout, return a copy of x unchanged.
    """
    raise NotImplementedError("HINT: each block of orig input samples gives new output samples. Which zeros must "
                              "surround x?")


def pick_nearest(x: np.ndarray, fin: int, fout: int) -> np.ndarray:
    """Change rate with no filter: output n is the input sample nearest to n * fin / fout.

    For an integer ratio this is x[::ratio]. Same output length as resample().
    """
    raise NotImplementedError("HINT: compute the index array, then use it once.")


def downmix(stereo: np.ndarray, maxval: float | None) -> np.ndarray:
    """Mono from [samples, 2], by the rule Lesson 1.4 read from the ffmpeg source.

    Both coefficients start at sqrt(1/2). If maxval is given (1.0 for s16 output) and the
    row's absolute sum exceeds it, scale the row so that the sum equals maxval.
    maxval=None models float output, which is not renormalized.
    """
    raise NotImplementedError("HINT: start with the coefficients and apply the rule to them, not to the audio.")
