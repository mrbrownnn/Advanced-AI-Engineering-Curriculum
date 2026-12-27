"""The token-contract calculator (Lessons 10.1, 10.4, 10.5). You write the TODOs.

A contract fixes how many tokens one second of audio costs. Durations are seconds and
may be int, float or str. Convert them with `exact` before any ceiling: in floating
point 0.28 * 25 is slightly more than 7.
"""
from __future__ import annotations

import math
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
    return math.ceil(exact(seconds) * c.frame_rate)


def ar_steps(c: TokenContract, seconds) -> int:
    """Sequential AR steps for `seconds` of new audio, including the EOS step."""
    return math.ceil(Fraction(frames(c, seconds), c.group)) + 1


def nar_passes(c: TokenContract) -> int:
    """Passes that fill the codebooks after the first one."""
    return c.codebooks - 1


def flat_passes(c: TokenContract, seconds) -> int:
    """Steps of a flat AR model over every token of the grid, including one EOS step."""
    return frames(c, seconds) * c.codebooks + 1


def last_context(c: TokenContract, prompt_s, target_s, text_tokens: int = 0) -> int:
    """Positions the last AR step (the EOS step) attends to.

    One position per AR group of prompt audio, one per AR group already generated, and
    one per text token. Prompt and target are grouped separately.
    """
    return ar_steps(c, prompt_s) - 1 + ar_steps(c, target_s) - 1 + text_tokens


def bit_rate(c: TokenContract) -> float | None:
    """Nominal bit/s of the token stream; None when tokens are continuous."""
    return None if c.vocab is None else float(c.frame_rate) * c.codebooks * math.log2(c.vocab)


def pipeline_counts(cfg: dict, seconds) -> dict[str, int]:
    """CosyVoice 2 chain for `seconds` of audio.

    cfg has sample_rate, token_frame_rate, token_mel_ratio and mix_ratio = [text, speech].
    Return {"tokens", "mel_frames", "samples", "chunks"}; chunks are interleave chunks and
    the last one may be partial. Compute each stage from the previous one.
    """
    tokens = math.ceil(exact(seconds) * cfg["token_frame_rate"])
    mel = tokens * cfg["token_mel_ratio"]
    hop = Fraction(cfg["sample_rate"], cfg["token_frame_rate"] * cfg["token_mel_ratio"])
    return {"tokens": tokens, "mel_frames": mel, "samples": int(mel * hop),
            "chunks": math.ceil(Fraction(tokens, cfg["mix_ratio"][1]))}


def fsq_token_id(levels: list[int], k: int) -> int:
    """Token id of FSQ levels in 0..2k, index 0 first. Raise ValueError for a level out of range."""
    if any(not 0 <= v <= 2 * k for v in levels):
        raise ValueError("level out of range")
    return sum(v * (2 * k + 1) ** j for j, v in enumerate(levels))
