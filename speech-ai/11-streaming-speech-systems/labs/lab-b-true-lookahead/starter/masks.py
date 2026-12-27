"""Mask and receptive-field arithmetic (Lesson 11.2). You write the bodies.

A "reads" matrix is a NumPy bool array of shape (size, size): reads[i, j] is True when output
frame i may read input frame j. `chunk` is in encoder frames and is at least 1.
"""
from __future__ import annotations

import numpy as np


def chunk_mask(size: int, chunk: int, left: int = -1) -> np.ndarray:
    """Attention reads: frame i sees every frame of its own chunk, and `left` chunks before it
    (all earlier chunks when left < 0). The last chunk may be shorter."""
    raise NotImplementedError("HINT: Lesson 11.2 gives start and end for row i.")


def conv_reads(size: int, kernel: int, mode: str, chunk: int) -> np.ndarray:
    """Depthwise convolution reads, for an odd kernel. Modes:

    "causal":    the frame itself and the kernel - 1 frames before it
    "symmetric": kernel // 2 frames on each side
    "chunk":     as symmetric, but never past the last frame of the frame's own chunk
    """
    raise NotImplementedError("HINT: write each mode as a condition on j - i.")


def compose(later: np.ndarray, earlier: np.ndarray) -> np.ndarray:
    """Reads of two layers in sequence, from the input of `earlier` to the output of `later`."""
    raise NotImplementedError("HINT: i reaches j if some middle frame connects them.")


def stack_reads(size: int, layers: int, kernel: int, mode: str, chunk: int, left: int = -1) -> np.ndarray:
    """Reads of `layers` blocks. In a block attention comes first, then convolution. Both have a
    residual connection, so each also reads the frame itself."""
    raise NotImplementedError("HINT: one block first, then repeat.")


def lookahead_frames(reads: np.ndarray) -> np.ndarray:
    """Per output frame: how many frames after itself is the last one it reads (0 if none)."""
    raise NotImplementedError("HINT: find the last True in each row.")


def algorithmic_latency(chunk_frames: int, right_chunks: int, frame_s: float) -> tuple[float, float, float]:
    """(C, A, mean latency without compute), in seconds, for a chunk-masked encoder that also waits
    for `right_chunks` whole chunks of right context."""
    raise NotImplementedError("HINT: for a pure chunk mask A is 0. The wait inside the chunk is already in C.")


def training_chunk(draw: int, max_len: int, max_chunk: int = 25, full_context: bool = True) -> int:
    """The chunk size of one training batch from a uniform draw in [1, max_len), by the WeNet
    rule in Lesson 11.2. Return max_len for full context."""
    raise NotImplementedError("HINT: the rule has two branches, and one of them needs full_context.")
