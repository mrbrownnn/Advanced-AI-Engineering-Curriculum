"""Decoding with CTC posteriors and a word LM (Lesson 5.2). You write the TODOs.

The prefix beam search itself is provided in bugged_beam.py. It calls your fused_score.
"""
from __future__ import annotations


def greedy(log_probs, blank: int = 0) -> list[int]:
    """Best-path decoding: argmax per frame, then collapse. Returns label ids."""
    raise NotImplementedError("HINT: you already wrote the collapse map in ctc.py.")


def fused_score(log_ctc: float, log_lm: float, n_words: int, alpha: float, beta: float) -> float:
    """The shallow-fusion score of one hypothesis. All logs are natural."""
    raise NotImplementedError("HINT: the acoustic score has weight 1.")


def tie_beta(a, b, alpha: float) -> float:
    """The word bonus at which hypotheses a and b score the same.

    a and b are (log_ctc, log_lm, n_words). ValueError when they have equal word counts.
    """
    raise NotImplementedError("HINT: both scores are straight lines in beta.")


def pick_weights(dev_grid: dict) -> tuple[float, float]:
    """The (alpha, beta) key with the lowest dev "wer". Ties: lowest "ins", then the smallest key.

    dev_grid maps (alpha, beta) to a dict with "wer", "sub", "ins", "del".
    """
    raise NotImplementedError("HINT: this function must never see a test-set number.")
