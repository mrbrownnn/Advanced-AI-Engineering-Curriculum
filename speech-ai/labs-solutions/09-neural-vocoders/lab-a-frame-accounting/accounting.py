"""Reference: frame, sample and receptive-field arithmetic (Lessons 9.1-9.3)."""
from __future__ import annotations

import math


def side_padding(rule: str, n_fft: int, hop: int) -> int:
    if rule == "center":
        return n_fft // 2
    if rule != "manual":
        raise ValueError(f"unknown padding rule {rule!r}")
    if (n_fft - hop) % 2:
        raise ValueError("n_fft - hop is odd: the two sides cannot be equal")
    return (n_fft - hop) // 2


def frame_count(n: int, n_fft: int, hop: int, pad: int) -> int:
    room = n + 2 * pad - n_fft
    return 0 if room < 0 else 1 + room // hop


def end_difference(n: int, frames: int, hop: int) -> int:
    return frames * hop - n


def istft_length(frames: int, hop: int, trim: str) -> int:
    if trim not in ("same", "center"):
        raise ValueError(f"unknown trim {trim!r}")
    return (frames if trim == "same" else frames - 1) * hop


def tconv_length(length: int, rate: int, kernel: int, pad: int | None = None) -> int:
    if pad is None:
        pad = (kernel - rate) // 2
    return (length - 1) * rate - 2 * pad + kernel


def trace(rates, kernels, frames: int) -> list[int]:
    out = [frames]
    for u, k in zip(rates, kernels):
        out.append(tconv_length(out[-1], u, k))
    return out


def stack_problems(rates, kernels, hop: int) -> list[str]:
    problems = []
    if math.prod(rates) != hop:
        problems.append(f"product {math.prod(rates)} != hop {hop}")
    for i, (u, k) in enumerate(zip(rates, kernels)):
        if k < u or (k - u) % 2:
            problems.append(f"layer {i}: kernel {k} - rate {u} = {k - u}")
    return problems


def receptive_field(blocks: int, dilations=tuple(2 ** i for i in range(10)), kernel: int = 2) -> int:
    return 1 + blocks * (kernel - 1) * sum(dilations)


def mu_law_level(x: float, mu: int = 255) -> int:
    y = math.copysign(math.log1p(mu * abs(x)) / math.log1p(mu), x)
    return round((y + 1) / 2 * mu)
