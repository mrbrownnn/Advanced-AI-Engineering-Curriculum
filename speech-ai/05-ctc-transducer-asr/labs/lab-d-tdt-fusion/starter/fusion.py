"""LM fusion for transducers (Lesson 5.6). You write the TODOs. All logs are natural.

The beam search is provided (tdt_toy.beam_search). It calls your functions for every extension.
"""
from __future__ import annotations


def fused(log_e2e, log_ext, log_ilm, lam: float, mu: float):
    """Score of a token extension. Works for floats and for NumPy arrays. mu = 0 is shallow fusion."""
    raise NotImplementedError("HINT: Lesson 5.6. One LM is added and one is taken away.")


def tie_mu(x, y, lam: float) -> float:
    """The mu at which tokens x and y score the same. x, y: (log_e2e, log_ext, log_ilm).

    ValueError when the internal LM scores are equal.
    """
    raise NotImplementedError("HINT: both scores are straight lines in mu.")


def internal_lm(logits_without_acoustics, vocab: int):
    """Internal-LM estimate: natural-log probabilities over the `vocab` tokens, shape (vocab,).

    The input is one joint output (blank at index `vocab`) computed with the encoder term removed.
    """
    raise NotImplementedError("HINT: a language model has no blank, and its probabilities sum to 1.")


def term_recall(pairs, terms) -> float:
    """Share of domain-term occurrences in the references that the hypotheses contain.

    pairs: (reference tokens, hypothesis tokens). A term must appear contiguously. Per utterance and
    term, at most as many hits count as the reference has. nan when no reference has a term.
    """
    raise NotImplementedError("HINT: count each term in both sequences. Inventing a term must not raise recall.")
