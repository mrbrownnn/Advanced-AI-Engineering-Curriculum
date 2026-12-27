"""Pre-training losses and frozen targets (Lessons 3.4 and 3.5). You write this file.

Shapes: n masked steps, d feature size, K negatives, G groups with V entries, C clusters.
Every loss is a mean over masked steps, in nats, as a scalar tensor with gradients.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_negatives(n: int, K: int, generator: torch.Generator) -> torch.Tensor:
    """(n, K) indices of other masked steps of the same utterance; row t never contains t.

    Uniform over the other n - 1 steps, with replacement. Raise ValueError if n < 2.
    """
    raise NotImplementedError("HINT: draw from n - 1 values, then move the values that would hit or pass t.")


def contrastive_loss(context, targets, negatives, kappa: float = 0.1):
    """Mean L_m. context, targets: (n, d). negatives: (n, K) indices into targets.

    Similarity is the cosine divided by kappa. The true target is always among the
    candidates. A negative whose vector is identical to the true target is removed from
    the candidates (the `neg_is_pos` rule), because no model could tell them apart.
    """
    raise NotImplementedError("HINT: build n rows of K + 1 logits with the true target in a known column.")


def perplexity(logits):
    """Codebook perplexity of quantizer logits (frames, G, V): a scalar between G and G * V.

    Average the softmax over frames first, without Gumbel noise or temperature. Then take
    exp(entropy in nats) per group and add the groups. Probabilities of 0 are allowed.
    """
    raise NotImplementedError("HINT: a batch that uses every entry once has high perplexity, although each frame is certain.")


def diversity_loss(logits):
    """0 when every entry of every group is used equally, close to 1 at collapse."""
    raise NotImplementedError("HINT: what share of the G * V entries is not in use?")


def cluster_loss(context, label_embeddings, labels, temperature: float = 0.1):
    """HuBERT-style cross entropy. context (n, d), label_embeddings (C, d), labels (n,).

    Logits are cosines between context and every label embedding, divided by temperature.
    """
    raise NotImplementedError("HINT: normalize both sides, then this is an ordinary classification loss.")


def bestrq_labels(x, projection, codebook, normalize: bool = True):
    """BEST-RQ label of each frame. x (frames, d), projection (h, d), codebook (C, h).

    With normalize=True, each input dimension first gets zero mean and unit variance over
    the frames; a constant dimension becomes 0. Labels are the nearest codeword after both
    sides are l2-normalized.
    """
    raise NotImplementedError("HINT: for unit vectors, the nearest codeword is the one with the largest cosine.")


def code_usage(labels, size: int) -> tuple[int, float]:
    """(number of different codes used, exp(entropy) of the label histogram)."""
    raise NotImplementedError("HINT: a code used once and a code used a thousand times both count as used. The second number tells them apart.")
