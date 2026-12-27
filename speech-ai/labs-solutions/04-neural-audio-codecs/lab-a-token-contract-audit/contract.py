"""Token contract: every rate recomputed from strides, sample rate, levels and codebook size."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Contract:
    sample_rate: int
    hop: int
    levels: int
    trained_levels: int
    codebook_size: int

    @property
    def frame_rate(self) -> Fraction:
        return Fraction(self.sample_rate, self.hop)

    @property
    def frame_ms(self) -> float:
        return float(1000 / self.frame_rate)

    @property
    def bits_per_frame(self) -> float:
        return self.levels * math.log2(self.codebook_size)

    @property
    def nominal_bps(self) -> float:
        return float(self.frame_rate) * self.bits_per_frame

    @property
    def token_rate(self) -> float:
        return float(self.frame_rate * self.levels)


def from_card(card, levels: int | None = None) -> Contract:
    levels = card.served_levels if levels is None else levels
    if not 1 <= levels <= card.trained_levels:
        raise ValueError(f"levels={levels}, trained={card.trained_levels}")
    hop = math.prod(card.strides) * card.extra_downsample
    return Contract(card.sample_rate, hop, levels, card.trained_levels, card.codebook_size)


def frames_for(contract: Contract, n_samples: int) -> int:
    return -(-n_samples // contract.hop)


def levels_for_bandwidth(contract: Contract, kbps: float) -> int:
    per_level = float(contract.frame_rate) * math.log2(contract.codebook_size)
    levels = max(1, math.floor(1000 * kbps / per_level))
    if levels > contract.trained_levels:
        raise ValueError(f"{kbps} kbps needs {levels} levels, trained={contract.trained_levels}")
    return levels


def audit_headline(card, contract: Contract, rel_tol: float = 1e-3) -> dict[str, dict]:
    recomputed = {"frame_rate_hz": float(contract.frame_rate), "kbps": contract.nominal_bps / 1000,
                  "levels": contract.levels, "compression": 16 * contract.sample_rate / contract.nominal_bps}
    out = {}
    for field, claim in card.headline.items():
        error = abs(claim - recomputed[field]) / recomputed[field]
        if error > rel_tol:
            out[field] = {"headline": claim, "recomputed": recomputed[field], "rel_error": error}
    return out


def check_codes(contract: Contract, shape: tuple[int, ...], n_samples: int) -> list[str]:
    if len(shape) != 3:
        return [f"rank: want 3 axes [batch, levels, frames], got {shape}"]
    want, problems = frames_for(contract, n_samples), []
    if shape[1] != contract.levels:
        problems.append(f"levels: want {contract.levels}, got {shape[1]}")
    if shape[2] != want:
        problems.append(f"frames: want {want}, got {shape[2]}")
    return problems
