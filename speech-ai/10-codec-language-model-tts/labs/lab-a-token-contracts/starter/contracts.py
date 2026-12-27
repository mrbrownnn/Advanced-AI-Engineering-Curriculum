"""The token-contract calculator (Lessons 10.1, 10.4, 10.5). You write the TODOs.

A contract fixes how many tokens one second of audio costs. Durations are seconds and
may be int, float or str. Convert them with `exact` before any ceiling: in floating
point 0.28 * 25 is slightly more than 7.
"""
from __future__ import annotations


from dataclasses import dataclass
from fractions import Fraction

import yaml


@dataclass(frozen=True)
class TokenContract:
    name: str
    frame_rate: Fraction      # token frames per second, r
    codebooks: int            # Q
    vocab: int | None         # V per codebook; None for continuous latents
    group: int = 1            # G, codebook-1 frames emitted by one AR step


def exact(seconds) -> Fraction:
    """Provided. The decimal number as written, without binary rounding."""
    return Fraction(str(seconds))


def load_contracts(path) -> tuple[dict[str, TokenContract], dict]:
    """Provided. ({name: contract}, CosyVoice 2 pipeline constants)."""
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    out = {}
    for name, c in doc["contracts"].items():
        rate = Fraction(c["frame_rate"]) if "frame_rate" in c else Fraction(c["sample_rate"], c["hop"])
        out[name] = TokenContract(name, rate, c["codebooks"], c["vocab"], c["group"])
    return out, doc["cosyvoice2_pipeline"]


def frames(c: TokenContract, seconds) -> int:
    """Token frames that cover `seconds`; a partial last frame counts as one frame."""
    raise NotImplementedError("HINT: a partial frame still needs a token. Which conversion keeps the duration exact?")


def ar_steps(c: TokenContract, seconds) -> int:
    """Sequential AR steps for `seconds` of new audio, including the EOS step."""
    raise NotImplementedError("HINT: frames first, then groups, then the EOS step.")


def nar_passes(c: TokenContract) -> int:
    """Passes that fill the codebooks after the first one."""
    raise NotImplementedError("HINT: does this number depend on the duration?")


def flat_passes(c: TokenContract, seconds) -> int:
    """Steps of a flat AR model over every token of the grid, including one EOS step."""
    raise NotImplementedError("HINT: every cell of the T x Q grid is one step.")


def last_context(c: TokenContract, prompt_s, target_s, text_tokens: int = 0) -> int:
    """Positions the last AR step (the EOS step) attends to.

    One position per AR group of prompt audio, one per AR group already generated, and
    one per text token. Prompt and target are grouped separately.
    """
    raise NotImplementedError("HINT: count AR positions, not frames. The EOS step sees all of them.")


def bit_rate(c: TokenContract) -> float | None:
    """Nominal bit/s of the token stream; None when tokens are continuous."""
    raise NotImplementedError("HINT: rate times codebooks times bits per token. Does grouping appear?")


def pipeline_counts(cfg: dict, seconds) -> dict[str, int]:
    """CosyVoice 2 chain for `seconds` of audio.

    cfg has sample_rate, token_frame_rate, token_mel_ratio and mix_ratio = [text, speech].
    Return {"tokens", "mel_frames", "samples", "chunks"}; chunks are interleave chunks and
    the last one may be partial. Compute each stage from the previous one.
    """
    raise NotImplementedError("HINT: write the chain tokens -> mel -> samples with each ratio from cfg.")


def fsq_token_id(levels: list[int], k: int) -> int:
    """Token id of FSQ levels in 0..2k, index 0 first. Raise ValueError for a level out of range."""
    raise NotImplementedError("HINT: a number in base 2k + 1, least significant digit first.")
