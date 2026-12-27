"""Dynamic batching service for checkpoints that expect an attention mask.

run() takes clips in any order and returns one feature tensor per clip, in the same order,
with padding frames removed. Uses your batching.py for buckets, padding and normalization.
"""
from __future__ import annotations

import torch

from batching import bucket, make_batch, real_frames


class DynamicBatcher:
    def __init__(self, model, do_normalize: bool, max_ratio: float = 0.7, max_clips: int = 8):
        self.model, self.do_normalize = model, do_normalize
        self.max_ratio, self.max_clips = max_ratio, max_clips

    def _mask(self, lengths, samples: int) -> torch.Tensor:
        frames = real_frames(samples)
        relative = torch.tensor(lengths, dtype=torch.float64) / samples
        keep = torch.round(relative * frames).long()
        return torch.arange(frames)[None] < keep[:, None]

    @torch.no_grad()
    def run(self, clips) -> list[torch.Tensor]:
        out = [None] * len(clips)
        for group in bucket([len(c) for c in clips], self.max_ratio, self.max_clips):
            batch, lengths = make_batch([clips[i] for i in group], self.do_normalize)
            features, _ = self.model(batch, self._mask(lengths, batch.shape[1]))
            for row, i in enumerate(group):
                out[i] = features[row, :real_frames(lengths[row])]
        return out
