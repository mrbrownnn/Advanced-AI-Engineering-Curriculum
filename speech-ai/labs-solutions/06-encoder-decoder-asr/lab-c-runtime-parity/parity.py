"""Reference: make two runtime configurations comparable, then explain what is left. You write this file."""
from __future__ import annotations

from dataclasses import fields, replace

from runtimes import Config
from wordtools import edit_distance

IDENTITY = ("name", "ratio_unit", "batched", "jitter")   # what a runtime is, not what you can set


def active_guards(c: Config) -> set[str]:
    """Guards that can change an output under this configuration. A subset of:

    "fallback"  a retry can happen: a ratio or logprob threshold is set AND there is a
                second temperature to retry at
    "skip"      a window can be skipped: a no-speech threshold is set
    "vad"       audio is removed before decoding
    A threshold that is set but can have no effect is not active.
    """
    out = set()
    if (c.ratio_threshold is not None or c.logprob_threshold is not None) and len(c.temperatures) > 1:
        out.add("fallback")
    if c.no_speech_threshold is not None:
        out.add("skip")
    if c.vad_onset is not None:
        out.add("vad")
    return out


def align(c: Config, reference: Config, token_threshold: float) -> Config:
    """c with every settable parameter copied from the reference; IDENTITY fields stay.

    The ratio threshold is the exception: when the two units differ, a "token_bytes"
    runtime gets `token_threshold`. A reference threshold of None stays None. The
    reference always measures "text" here.
    """
    new = {f.name: getattr(reference, f.name) for f in fields(Config) if f.name not in IDENTITY}
    if c.ratio_unit != reference.ratio_unit and reference.ratio_threshold is not None:
        new["ratio_threshold"] = token_threshold
    return replace(c, **new)


def one_at_a_time(start: Config, target: Config) -> dict[str, Config]:
    """{field name: start with only that field changed to the target's value}, for fields that differ.

    IDENTITY fields are left out.
    """
    return {f.name: replace(start, **{f.name: getattr(target, f.name)}) for f in fields(Config)
            if f.name not in IDENTITY and getattr(start, f.name) != getattr(target, f.name)}


def disagreement(a: list[str], b: list[str]) -> float:
    """Word edits between two transcripts over the length of the longer one. 0.0 when both are empty.

    This compares two outputs. It is not WER: neither side is the truth.
    """
    return edit_distance(a, b) / max(len(a), len(b)) if a or b else 0.0


def first_divergence(a, b) -> float | None:
    """Start time of the first segment where two outputs differ; None when they are equal.

    a and b are lists of (start, end, [words]) in time order. Compare the words only, not
    the times. Return the earlier of the two start times at the first position that differs.
    When one list is a prefix of the other, return the start of the first extra segment.
    """
    for x, y in zip(a, b):
        if x[2] != y[2]:
            return min(x[0], y[0])
    longer = a if len(a) > len(b) else b
    return longer[min(len(a), len(b))][0] if len(a) != len(b) else None
