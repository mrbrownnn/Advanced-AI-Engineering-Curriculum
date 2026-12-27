"""The fixed evaluation protocol: one noise seed, one reference set, one sample count.

Every checkpoint of every model is scored on the same noise, so a change in a score comes
from the model. Samples are generated in chunks to keep memory flat.
"""
from __future__ import annotations

import torch

from metrics import covered_modes, frechet_distance, mode_shares, off_manifold_share, precision_recall
from ring import CENTERS, STD, noise, sample_ring


class Evaluator:
    def __init__(self, n: int = 2000, seed: int = 0, chunk: int = 250):
        self.n, self.seed, self.chunk = n, seed, chunk
        self.reference = sample_ring(n, seed=10_000 + seed)

    @torch.no_grad()
    def draw(self, sampler) -> torch.Tensor:
        """n samples; the same call always returns the same points."""
        out = []
        for start in range(0, self.n, self.chunk):
            gen = torch.Generator().manual_seed(self.seed)
            out.append(sampler(noise(min(self.chunk, self.n - start), gen)))
        return torch.cat(out)

    def score(self, sampler) -> dict:
        fake = self.draw(sampler)
        shares = mode_shares(fake, CENTERS, STD)
        precision, recall = precision_recall(self.reference, fake)
        return {"covered": covered_modes(shares), "off_manifold": off_manifold_share(shares),
                "fid": frechet_distance(self.reference, fake), "precision": precision, "recall": recall,
                "shares": [round(v, 4) for v in shares.tolist()]}
