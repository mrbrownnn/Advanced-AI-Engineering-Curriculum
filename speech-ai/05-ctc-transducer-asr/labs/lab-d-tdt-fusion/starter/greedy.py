"""Greedy RNN-T and TDT decoding, call counts, and the TDT recursion (Lesson 5.5). You write the TODOs.

Conventions (NeMo counting): `vocab` tokenizer pieces have ids 0 ... vocab - 1, the blank has id
`vocab`, and a TDT joint appends one logit per duration. `joint(t, tokens_so_far)` returns
a 1-D array of logits. Every call to it is one joint call. Frames count from 0.
"""
from __future__ import annotations

from typing import NamedTuple


class Step(NamedTuple):
    """One joint call."""
    t: int            # frame at which the call was made
    token: int        # symbol chosen, the blank included
    advance: int      # frames moved after this call


def head_kind(width: int, vocab: int, n_durations: int) -> str:
    """'rnnt' or 'tdt' from the joint's output width. ValueError for any other width."""
    raise NotImplementedError("HINT: 1024 pieces and 5 durations: 1025 or 1030. 1029 is a counting mistake.")


def rnnt_greedy(joint, n_frames: int, vocab: int, max_symbols: int = 5) -> list[Step]:
    """One Step per joint call. A token keeps the frame, a blank advances by 1.

    After `max_symbols` tokens at one frame, go to the next frame without another call.
    ValueError when the joint has the wrong width: a slice must never hide it.
    """
    raise NotImplementedError("HINT: when all goes well this makes T + U calls.")


def tdt_greedy(joint, n_frames: int, vocab: int, durations, max_symbols: int = 5) -> list[Step]:
    """One Step per joint call. Token and duration are two separate argmaxes.

    Two rules keep it moving. A blank with duration 0 advances 1. The `max_symbols`-th call in a
    row with predicted duration 0 also advances 1 (its token is kept). Stop when t >= n_frames.
    ValueError when the joint has the wrong width.
    """
    raise NotImplementedError("HINT: replay the five-step 'hi' table of Lesson 5.5 by hand.")


def tokens_of(steps, vocab: int) -> list[int]:
    """The transcript of a trace."""
    raise NotImplementedError("HINT: blanks are not text.")


def rnnt_calls(t: int, u: int) -> int:
    """Joint calls of RNN-T greedy for T frames and U tokens."""
    raise NotImplementedError("HINT: one per blank and one per token.")


def tdt_min_calls(t: int, u: int, d_max: int) -> int:
    """Lower bound on TDT joint calls."""
    raise NotImplementedError("HINT: two limits. Every token needs a call; every call moves at most d_max.")


def batched_calls(traces, rule: str) -> int:
    """Batched joint calls needed to replay one trace (list of Steps) per utterance.

    'independent': every utterance has its own clock. The batch ends with its longest trace.
    'lockstep': one shared clock. The batch visits, in order, every frame at which ANY utterance
    has a call, and stays there as long as the utterance with the most calls at that frame.
    This is a simple model of advancing by the batch minimum. ValueError for another rule.
    """
    raise NotImplementedError("HINT: for lockstep, count calls per frame and per utterance first.")


def tdt_log_likelihood(token_lp, duration_lp, targets, durations) -> float:
    """ln P(targets | x) by the TDT recursion.

    token_lp (T, U + 1, vocab + 1) and duration_lp (T, U + 1, D) are log-probabilities at each node.
    A blank may not use duration 0 (its probability is dropped, not redistributed). A path
    must land exactly on frame T; arcs that jump past it do not count.
    """
    raise NotImplementedError("HINT: push mass forward from (t, u). In what order do you visit nodes if d may be 0?")
