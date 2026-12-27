"""The byte-ratio length rule, and a syllable-based replacement (Lesson 8.7). You write the TODOs."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Trace:
    """What a service should log for every request."""
    ref_frames: int          # prompt mel frames
    ref_bytes: int
    gen_bytes: int
    local_speed: float
    generated: int           # total - ref_frames
    total: int


def frames(seconds: float, sample_rate: int = 24000, hop: int = 256) -> int:
    """Whole mel frames in this much audio, truncated as in the pinned length code."""
    raise NotImplementedError("HINT: Lesson 8.7 gets 468 for 5 s, not 469.")


def byte_rule(ref_frames: int, ref_text: str, gen_text: str, speed: float = 1.0,
              fix_seconds: float | None = None, short_override: bool = True) -> Trace:
    """The pinned rule, plus two switches for replays.

    fix_seconds: total length including the prompt; it replaces the ratio when it is given.
    short_override=False turns off the slowdown of short texts.
    The floor from CFM.sample applies last in every case: at least one frame more than the prompt,
    and at least one more than the characters of both texts together.
    """
    raise NotImplementedError("HINT: bytes are not characters. The order of the divisions decides the truncation.")


def count_syllables(text: str) -> int:
    """A rough count that works for both scripts.

    Each CJK ideograph (U+4E00 to U+9FFF) is one. Each Latin word, lower-cased, counts its groups of
    a e i o u y, minus one for a silent final "e" (a final e after a letter that is neither a vowel nor
    "l", when the word has another group), and at least one.
    """
    raise NotImplementedError("HINT: ships 1, page 1, order 2, available 4, the 1.")


def syllable_rule(ref_seconds: float, ref_text: str, gen_text: str, ref_lang: str, gen_lang: str,
                  nominal: dict, edge_seconds: float = 0.15, final_extra: float = 0.6) -> int:
    """Generated frames (without the prompt) for a natural reading in the prompt's tempo.

    nominal: {"en": seconds per syllable, "zh": ...}. An utterance of n syllables in language g takes
    edge_seconds + tempo * nominal[g] * (n + final_extra). Solve the prompt for tempo, then apply it to
    the new text. ValueError when the prompt is not longer than edge_seconds.
    """
    raise NotImplementedError("HINT: silence and the long last syllable do not grow with the text.")


def slice_name(gen_bytes: int, ref_lang: str, gen_lang: str) -> str:
    """"under 10 bytes" (checked first), "cross-script", or "same script"."""
    raise NotImplementedError("HINT: an aggregate hides both failures of Incident 08.1.")
