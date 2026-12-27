"""Provided. A tiny joint quantizer and context network trained with your losses.

Data: a hidden class holds for a few frames, and a frame is its class vector plus noise. So
the class of a masked frame can be guessed from its neighbours. This keeps the mechanism of
Lesson 3.4 (targets learned together with the predictor). It is not wav2vec 2.0.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from masking import sample_mask
from objectives import contrastive_loss, diversity_loss, perplexity, sample_negatives

CLASSES, DIM, GROUPS, ENTRIES, CODE = 24, 16, 2, 16, 8


def batch(generator, class_vectors, sequences=8, frames=100):
    """Feature sequences (sequences, frames, DIM)."""
    change = torch.rand(sequences, frames, generator=generator) < 0.2
    fresh = torch.randint(0, CLASSES, (sequences, frames), generator=generator)
    classes = fresh.clone()
    for t in range(1, frames):
        classes[:, t] = torch.where(change[:, t], fresh[:, t], classes[:, t - 1])
    return class_vectors[classes] + 0.3 * torch.randn(sequences, frames, DIM, generator=generator)


class JointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_logits = nn.Linear(DIM, GROUPS * ENTRIES)
        self.codebook = nn.Parameter(torch.randn(GROUPS, ENTRIES, CODE))
        self.mask_vector = nn.Parameter(torch.randn(DIM))
        self.context = nn.Sequential(nn.Conv1d(DIM, 48, 9, padding=4), nn.GELU(),
                                     nn.Conv1d(48, GROUPS * CODE, 9, padding=4))

    def quantize(self, x, tau):
        """Quantizer sees the unmasked input. Returns (targets, logits without noise)."""
        logits = self.to_logits(x).unflatten(-1, (GROUPS, ENTRIES))
        hard = F.gumbel_softmax(logits, tau=tau, hard=True)
        return torch.einsum("...gv,gvc->...gc", hard, self.codebook).flatten(-2), logits

    def predict(self, x, mask):
        return self.context(torch.where(mask[..., None], self.mask_vector, x).transpose(1, 2)).transpose(1, 2)


def train(diversity_weight, seed, steps=250, K=20, mask_prob=0.5, span=5, every=25):
    """Return one log row per `every` steps: step, contrastive loss, perplexity (maximum 32)."""
    torch.manual_seed(seed)
    rng, generator = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    vectors, model, log = torch.randn(CLASSES, DIM, generator=generator), JointModel(), []
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    for step in range(steps + 1):
        x = batch(generator, vectors)
        mask = torch.stack([torch.from_numpy(sample_mask(rng, x.shape[1], mask_prob, span)) for _ in x])
        targets, logits = model.quantize(x, tau=max(0.5, 2 * 0.99 ** step))
        context = model.predict(x, mask)
        contrast = torch.stack([contrastive_loss(context[b, mask[b]], targets[b, mask[b]],
                                                 sample_negatives(int(mask[b].sum()), K, generator))
                                for b in range(len(x))]).mean()
        loss = contrast + diversity_weight * diversity_loss(logits.flatten(0, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % every == 0:
            log.append({"step": step, "contrastive": float(contrast.detach()),
                        "perplexity": float(perplexity(logits.detach().flatten(0, 1)))})
    return log
