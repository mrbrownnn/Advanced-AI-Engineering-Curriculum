"""Training losses and negative arithmetic (Lesson 9.7). Fill the TODOs."""
from __future__ import annotations

import numpy as np  # noqa: F401


def info_nce(scores, pos, scale: float, mask=None):
    """Softmax contrastive loss over shared candidate columns.

    scores: (B, C) similarities. pos: length-B column index of each query's positive.
    scale: 1 / temperature. mask: optional (B, C) bool; True removes the candidate from
    that query's softmax. ValueError if a mask hides a query's own positive.
    Returns (loss, grad, probs): mean loss; d loss / d scores with shape (B, C), including
    the scale and the 1/B; softmax probabilities (0 where masked).
    Must stay finite for scale * score in the thousands.
    """
    raise NotImplementedError("HINT: per query, d loss / d logit = probability - 1[positive]")


def margin_mse(s_pos, s_neg, t_pos, t_neg):
    """Mean of (student margin - teacher margin)^2 over triplets (four arrays of length B).

    Returns (loss, d loss / d s_pos, d loss / d s_neg).
    """
    raise NotImplementedError("HINT: only differences enter; what happens to a constant teacher offset?")


def nominal_negatives(W: int, B: int, n: int, gathered: bool = True) -> dict:
    """Negative columns each query sees: {"total", "explicit", "other_positives"}.

    W devices, B queries per device, n explicit negatives per query. All columns are shared.
    Without gathering a device sees only its own batch.
    """
    raise NotImplementedError("HINT: count all columns, then remove the query's own positive")


def p_any_false_negative(f: float, n: int) -> float:
    """Chance of at least one false negative among n, each wrong independently with rate f."""
    raise NotImplementedError("HINT: take the complement")
