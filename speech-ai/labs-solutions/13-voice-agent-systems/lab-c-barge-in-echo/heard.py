"""What the user heard, and what an interruption cost (Lesson 13.4). You write the functions."""
from __future__ import annotations


def heard_words(word_ends, played_ms: float) -> int:
    """Words that finished by played_ms. A word cut in the middle does not count."""
    return sum(end <= played_ms for end in word_ends)


def history_entry(words, word_ends, played_ms: float) -> str:
    """The assistant message to store.

    All words heard: the full text. Some heard: those words, then "[interrupted]".
    None heard: only "[interrupted]".
    """
    n = heard_words(word_ends, played_ms)
    return " ".join([*words[:n], *([] if n == len(words) else ["[interrupted]"])])


def stop_terms(speech_start: float, pause_sent: float, pause_arrived: float, silent_at: float) -> dict:
    """L_stop and its terms: detect, cancel, flush, total. All times are on one clock, in ms."""
    return {"detect": pause_sent - speech_start, "cancel": pause_arrived - pause_sent,
            "flush": silent_at - pause_arrived, "total": silent_at - speech_start}


def false_stops_per_minute(false_stops: int, agent_ms: float) -> float:
    """False stops per minute of agent audio that was really played."""
    return false_stops / (agent_ms / 60_000)
