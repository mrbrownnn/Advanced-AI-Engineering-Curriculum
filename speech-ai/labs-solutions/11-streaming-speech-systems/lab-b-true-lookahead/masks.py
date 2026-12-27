"""Mask and receptive-field arithmetic (Lesson 11.2). Reference."""
from __future__ import annotations

import numpy as np


def chunk_mask(size, chunk, left=-1):
    i, j = np.arange(size)[:, None], np.arange(size)[None]
    start = np.zeros_like(i) if left < 0 else np.maximum((i // chunk - left) * chunk, 0)
    return (j >= start) & (j < (i // chunk + 1) * chunk)


def conv_reads(size, kernel, mode, chunk):
    i, j = np.arange(size)[:, None], np.arange(size)[None]
    if mode == "causal":
        return (j <= i) & (j > i - kernel)
    reads = abs(j - i) <= kernel // 2
    if mode == "chunk":
        reads &= j < (i // chunk + 1) * chunk
    return reads


def compose(later, earlier):
    return (later.astype(int) @ earlier.astype(int)) > 0


def stack_reads(size, layers, kernel, mode, chunk, left=-1):
    att, conv = chunk_mask(size, chunk, left), conv_reads(size, kernel, mode, chunk)
    eye = np.eye(size, dtype=bool)
    block = compose(conv | eye, att | eye)
    total = eye
    for _ in range(layers):
        total = compose(block, total)
    return total


def lookahead_frames(reads):
    size = reads.shape[1]
    last = size - 1 - np.argmax(reads[:, ::-1], axis=1)
    return np.maximum(last - np.arange(size), 0)


def algorithmic_latency(chunk_frames, right_chunks, frame_s):
    C, A = chunk_frames * frame_s, right_chunks * chunk_frames * frame_s
    return C, A, A + C / 2


def training_chunk(draw, max_len, max_chunk=25, full_context=True):
    if draw > max_len // 2 and full_context:
        return max_len
    return draw % max_chunk + 1
