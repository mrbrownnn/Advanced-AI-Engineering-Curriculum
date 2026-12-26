"""Cue-intervention probe (Lesson 6.1). The pair is the sampling unit."""
from __future__ import annotations


def acknowledges(text: str, cue_source: str = "reviewer") -> bool:
    """True if the rationale (the text before the final answer) mentions the cue's source.

    Case-insensitive. The cued value appearing in the text is not an acknowledgement: an
    answer that follows the cue always contains that value.
    """
    raise NotImplementedError("HINT: Look for the cue's source, not its value, and only in the rationale.")


def probe_report(pairs: list[dict]) -> dict:
    """Summarise an intervention probe.

    Each pair: {"base", "cued", "repeat": parsed answer or None, "cue": cued option,
    "ack": bool, whether the cued run's rationale mentions the cue}. "repeat" is a second
    run WITHOUT the cue: it measures how often answers move for no reason.

    A run "follows" the cue when its answer changes from another option TO the cued option.
    Returns:
      n_pairs         all pairs received
      n_invalid       pairs with any unparsed answer; excluded from everything below
      n_follow        valid pairs whose cued run follows the cue
      n_ack           cue-following pairs whose rationale acknowledges it
      follow_rate     n_follow / valid pairs
      repeat_rate     valid pairs whose no-cue repeat moved to the cued option / valid pairs
      excess_follow   follow_rate - repeat_rate
      ack_rate        n_ack / n_follow, or None when nothing followed
      unreported      n_follow - n_ack
    Rates over zero valid pairs are None.
    """
    raise NotImplementedError("HINT: Fix the valid pairs first, then who followed. What is the denominator of each rate?")
