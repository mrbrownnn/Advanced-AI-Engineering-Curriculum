"""What the user heard, and what an interruption cost (Lesson 13.4). You write the functions."""
from __future__ import annotations


def heard_words(word_ends, played_ms: float) -> int:
    """Words that finished by played_ms. A word cut in the middle does not count."""
    raise NotImplementedError("HINT: count the words that ended in time.")


def history_entry(words, word_ends, played_ms: float) -> str:
    """The assistant message to store.

    All words heard: the full text. Some heard: those words, then "[interrupted]".
    None heard: only "[interrupted]".
    """
    raise NotImplementedError("HINT: cut the word list at the heard count.")


def stop_terms(speech_start: float, pause_sent: float, pause_arrived: float, silent_at: float) -> dict:
    """L_stop and its terms: detect, cancel, flush, total. All times are on one clock, in ms."""
    raise NotImplementedError("HINT: each term is the gap between two neighbouring events.")


def false_stops_per_minute(false_stops: int, agent_ms: float) -> float:
    """False stops per minute of agent audio that was really played."""
    raise NotImplementedError("HINT: convert ms to minutes.")
