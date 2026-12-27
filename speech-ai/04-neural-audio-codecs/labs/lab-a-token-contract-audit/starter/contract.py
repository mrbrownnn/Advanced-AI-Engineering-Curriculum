"""Token contract: every rate recomputed from strides, sample rate, levels and codebook size."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Contract:
    sample_rate: int       # samples/s
    hop: int               # samples per frame, after every downsampling step
    levels: int            # levels emitted per frame
    trained_levels: int    # levels in the checkpoint
    codebook_size: int     # entries per level

    @property
    def frame_rate(self) -> Fraction:
        """Frames per second, exact. Never rounded, never a float."""
        raise NotImplementedError("HINT: Lesson 4.1, step 1. Fraction(a, b) keeps 44100/512 exact.")

    @property
    def frame_ms(self) -> float:
        """Duration of one frame in milliseconds."""
        raise NotImplementedError("HINT: how is a frame's duration related to the frame rate?")

    @property
    def bits_per_frame(self) -> float:
        """Fixed-width bits per frame over the emitted levels. May be non-integer."""
        raise NotImplementedError("HINT: one index selects one of codebook_size entries.")

    @property
    def nominal_bps(self) -> float:
        """Bits per second, without entropy coding."""
        raise NotImplementedError("HINT: bits per frame times frames per second.")

    @property
    def token_rate(self) -> float:
        """Indices per second. This is what a language model must produce."""
        raise NotImplementedError("HINT: drop the bits; count the indices.")


def from_card(card, levels: int | None = None) -> Contract:
    """Build the contract of a codec_cards.Card.

    levels: emitted levels; None means the card's default served count.
    Raise ValueError when levels is below 1 or above the trained count.
    """
    raise NotImplementedError("HINT: is the product of the strides the whole downsampling for every card?")


def frames_for(contract: Contract, n_samples: int) -> int:
    """Frames for a clip of n_samples when the codec pads on the right. 0 samples give 0 frames.
    Use integer arithmetic."""
    raise NotImplementedError("HINT: Lesson 4.1, step 5. What happens to a last, partly filled frame?")


def levels_for_bandwidth(contract: Contract, kbps: float) -> int:
    """EnCodec's rule: the most levels that fit into kbps, but at least 1.
    Raise ValueError if the answer exceeds trained_levels."""
    raise NotImplementedError("HINT: Lesson 4.4. What does one level cost per second in this contract?")


def audit_headline(card, contract: Contract, rel_tol: float = 1e-3) -> dict[str, dict]:
    """Compare each entry of card.headline with the recomputed value.

    Returns {field: {"headline", "recomputed", "rel_error"}} only for the fields whose
    rel_error = |headline - recomputed| / recomputed exceeds rel_tol.
    Fields: frame_rate_hz, kbps, levels (against contract.levels), compression (16-bit mono
    PCM at the same sample rate, divided by nominal_bps).
    """
    raise NotImplementedError("HINT: recompute first, then compare. Do not read the headline to compute anything.")


def check_codes(contract: Contract, shape: tuple[int, ...], n_samples: int) -> list[str]:
    """Compare a code tensor's shape with [batch, levels, frames].

    Returns one message per problem that names the wrong axis: "rank", "levels" or "frames".
    Empty list when it fits. After a "rank" problem, report nothing else.
    """
    raise NotImplementedError("HINT: Guided Practice (d). Which axis holds the levels?")
