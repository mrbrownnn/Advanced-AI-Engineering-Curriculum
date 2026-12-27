"""What the pinned code declares about three codecs, and what their headlines claim.

Every value is copied from README Lesson 4.1, 4.4 and the source map in section 05. Nothing
here was downloaded or executed. `strides` for EnCodec: only the product 320 is stated in
the README, so read the order of the factors at the pinned commit yourself.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Card:
    name: str
    sha: str                    # commit the README pins
    sample_rate: int            # samples per second
    strides: tuple[int, ...]    # encoder downsampling ratios
    extra_downsample: int       # a further resampling after the encoder (1 = none)
    codebook_size: int          # entries per level
    trained_levels: int         # levels in the checkpoint
    served_levels: int          # levels the default configuration emits
    quantizer: str
    causal: bool | None         # None = not stated in the README
    headline: dict              # frame_rate_hz, kbps, levels, compression, as quoted


CARDS = {
    "encodec_24khz": Card(
        "encodec_24khz", "0e2d0aed29362c8e8f52494baf3e6f99056b214f", 24_000, (2, 4, 5, 8), 1,
        1024, 32, 8, "RVQ", None,
        {"frame_rate_hz": 75, "kbps": 6.0, "levels": 8, "compression": 64.0}),
    "dac_44khz": Card(
        "dac_44khz", "c7cfc5d2647e26471dc394f95846a0830e7bec34", 44_100, (2, 4, 8, 8), 1,
        1024, 9, 9, "RVQ, factorized lookup", None,
        {"frame_rate_hz": 86, "kbps": 8.0, "levels": 9, "compression": 91.16}),
    "mimi": Card(
        "mimi", "e6a55d2722a65870ef52a6c9f6ecfc0e90f38362", 24_000, (8, 6, 5, 4), 2,
        2048, 32, 8, "split RVQ (1 semantic + 7 acoustic)", True,
        {"frame_rate_hz": 12.5, "kbps": 1.1, "levels": 8, "compression": 349.0}),
}
