"""Time to first audio and playout delay (Lessons 11.6 and 11.7). You write the bodies.

Two clocks appear in the README. Lesson 11.6 adds a client hold AFTER the first chunk has
arrived (`hold_s`). Lesson 11.7 measures the playout delay B from the START OF SYNTHESIS, so
that B already contains the first chunk's time and transport. `play` uses the second.
"""
from __future__ import annotations

ABBREVIATIONS = {"Dr.", "Mr.", "Mrs.", "Ms.", "St.", "e.g.", "i.e."}


def words_before_start(text: str, mode: str, lookahead: int = 2) -> int:
    """Words the TTS must have before it starts. mode "sentence": all words of the first sentence.
    A sentence ends at a word whose last character is . ? or !, unless it is in ABBREVIATIONS;
    without one, wait for the whole text. mode "stream": the first word plus `lookahead` more, or all."""
    raise NotImplementedError("HINT: '3.50' does not end with a full stop.")


def ttfa(words: int, words_per_s: float, first_chunk_s: float, transport_s: float, hold_s: float) -> float:
    """Start of the LLM output to the first audible sample."""
    raise NotImplementedError("HINT: Lesson 11.6. Which term is the text wait?")


def constant_rate_bound(first_chunk_s: float, rho: float, utterance_s: float, jitter_s: float) -> float:
    """Smallest safe B if audio is generated at a constant rate."""
    raise NotImplementedError("HINT: the rate only matters when it is slower than playback.")


def arrival_bound(chunks) -> float:
    """Smallest B for which these measured arrivals play without a gap. Lost chunks do not count."""
    raise NotImplementedError("HINT: a chunk is needed at B + tau.")


def play(chunks, delay_s: float) -> dict:
    """Play chunks in order, starting at delay_s. Chunks may arrive in any order.

    If a chunk is not there when it is needed, playback stops until it arrives (one underrun, with
    a gap), and everything after it is late by that gap. A lost chunk is concealed: playback
    goes on for its duration. Returns underruns, gap_s, lost, end_s (time when playback ends)."""
    raise NotImplementedError("HINT: one clock that moves by chunk duration, and jumps when it must wait.")
