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
    if n < 2:
        raise ValueError("a negative needs at least one other masked step")
    draw = torch.randint(0, n - 1, (n, K), generator=generator)
    return draw + (draw >= torch.arange(n)[:, None]).long()


def contrastive_loss(context, targets, negatives, kappa: float = 0.1):
    """Mean L_m. context, targets: (n, d). negatives: (n, K) indices into targets.

    Similarity is the cosine divided by kappa. The true target is always among the
    candidates. A negative whose vector is identical to the true target is removed from
    the candidates (the `neg_is_pos` rule), because no model could tell them apart.
    """
    wrong = targets[negatives]
    same = (wrong == targets[:, None]).all(-1)
    positive = F.cosine_similarity(context, targets, dim=-1)[:, None]
    logits = F.cosine_similarity(context[:, None], wrong, dim=-1).masked_fill(same, float("-inf"))
    logits = torch.cat([positive, logits], dim=1) / kappa
    return -torch.log_softmax(logits, dim=1)[:, 0].mean()


def perplexity(logits):
    """Codebook perplexity of quantizer logits (frames, G, V): a scalar between G and G * V.

    Average the softmax over frames first, without Gumbel noise or temperature. Then take
    exp(entropy in nats) per group and add the groups. Probabilities of 0 are allowed.
    """
    mean = logits.softmax(-1).mean(0)
    return torch.exp(-torch.special.xlogy(mean, mean).sum(-1)).sum()


def diversity_loss(logits):
    """0 when every entry of every group is used equally, close to 1 at collapse."""
    total = logits.shape[1] * logits.shape[2]
    return (total - perplexity(logits)) / total


def cluster_loss(context, label_embeddings, labels, temperature: float = 0.1):
    """HuBERT-style cross entropy. context (n, d), label_embeddings (C, d), labels (n,).

    Logits are cosines between context and every label embedding, divided by temperature.
    """
    logits = F.normalize(context, dim=-1) @ F.normalize(label_embeddings, dim=-1).T / temperature
    return F.cross_entropy(logits, labels)


def bestrq_labels(x, projection, codebook, normalize: bool = True):
    """BEST-RQ label of each frame. x (frames, d), projection (h, d), codebook (C, h).

    With normalize=True, each input dimension first gets zero mean and unit variance over
    the frames; a constant dimension becomes 0. Labels are the nearest codeword after both
    sides are l2-normalized.
    """
    if normalize:
        x = (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-5)
    projected = F.normalize(x @ projection.T, dim=-1)
    return (projected @ F.normalize(codebook, dim=-1).T).argmax(-1)


def code_usage(labels, size: int) -> tuple[int, float]:
    """(number of different codes used, exp(entropy) of the label histogram)."""
    share = torch.bincount(labels, minlength=size).double() / len(labels)
    return int((share > 0).sum()), float(torch.exp(-torch.special.xlogy(share, share).sum()))
