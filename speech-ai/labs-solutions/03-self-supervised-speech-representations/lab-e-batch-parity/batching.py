"""Padding, normalization, masks and parity for batched inference (Lesson 3.2). You write this file.

A clip is a 1-D float tensor of samples. `lengths` are true clip lengths in samples. A frame is
"real" when its whole 400-sample field lies inside the clip; frames are 320 samples apart.
"""
from __future__ import annotations

import torch


def normalize(wave):
    """(x - mean) / sqrt(variance + 1e-7) of one clip, with the population variance."""
    return (wave - wave.mean()) / (wave.var(unbiased=False) + 1e-7).sqrt()


def real_frames(samples: int) -> int:
    """Number of frames that see only real audio; 0 for clips shorter than the field."""
    return max(0, (samples - 400) // 320 + 1)


def make_batch(clips, do_normalize: bool, over: str = "clip", pad_to: int | None = None):
    """Return (batch, lengths): zero-padded clips, (clips, samples), and their true lengths.

    pad_to   total samples; default is the longest clip. ValueError if a clip is longer.
    over     "clip": normalize each clip on its own samples, then pad with zeros.
             "padded": pad first, then normalize each row over its padding too. This is the
             fault of the §06 break; build it so that you can measure it.
    """
    lengths = [len(c) for c in clips]
    total = max(lengths) if pad_to is None else pad_to
    if total < max(lengths):
        raise ValueError(f"pad_to={total} is shorter than the longest clip")
    batch = torch.zeros(len(clips), total)
    for row, clip in zip(batch, clips):
        row[:len(clip)] = normalize(clip) if do_normalize and over == "clip" else clip
    if do_normalize and over == "padded":
        batch = torch.stack([normalize(row) for row in batch])
    return batch, lengths


def frame_mask(lengths, total_samples: int):
    """(clips, frames) boolean mask of a batch with total_samples columns; True marks a real frame."""
    frames = torch.arange(real_frames(total_samples))
    return torch.stack([frames < real_frames(n) for n in lengths])


def padding_ratios(lengths, total_samples: int) -> list[float]:
    """Share of padding in each row of the batch."""
    return [1 - n / total_samples for n in lengths]


def max_difference(single, batched) -> float:
    """Largest absolute difference over real frames.

    single: list of (frames_i, d) outputs, one per clip run alone
    batched: (clips, frames, d) output of the padded batch, clips in the same order
    Frames that exist only because of padding are ignored.
    """
    return max(float((one - row[:len(one)]).abs().max()) for one, row in zip(single, batched, strict=True))


def bucket(lengths, max_ratio: float, max_clips: int) -> list[list[int]]:
    """Group clip indices into batches whose worst padding ratio is at most max_ratio.

    Every index appears exactly once. No batch has more than max_clips clips. Sort by length
    and fill greedily, so that max_ratio = 0 still batches clips of equal length.
    """
    batches = []
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        fits = batches and len(batches[-1]) < max_clips
        if fits and 1 - lengths[batches[-1][0]] / lengths[i] <= max_ratio:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches
