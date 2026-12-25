"""Tiled exact attention with online softmax (Lesson 5.1). You write this file.

Shapes, GQA mapping, and mask rules are in reference.py. Work in the dtype of q.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reference import Meter, visible  # noqa: F401  (you will need both)


@dataclass
class State:
    """Online softmax state for a tile of query rows. All values dimensionless
    except acc, which has the units of the value rows."""
    m: np.ndarray    # [nq]     largest score seen so far
    l: np.ndarray    # [nq]     sum of exp(score - m) over keys seen so far
    acc: np.ndarray  # [nq, d]  sum of exp(score - m) * value; NOT divided by l


def init_state(nq: int, d: int, dtype) -> State:
    """State before any key has been seen."""
    raise NotImplementedError("HINT: which m is correct when every score is negative?")


def update(state: State, scores: np.ndarray, values: np.ndarray) -> State:
    """Fold one key tile into the state and return the new state.

    scores [nq, tile] are already scaled; a masked key has score -inf.
    values [tile, d].
    Edge cases: a row may have every key of this tile masked, and that may happen
    before the row has seen any key. No NaN and no warning is allowed.
    Scores of magnitude 1e4 must not overflow.
    """
    raise NotImplementedError("HINT: the old state is relative to the old maximum; Lesson 5.1 names the factor.")


def finalize(state: State) -> tuple[np.ndarray, np.ndarray]:
    """Return (output [nq, d], lse [nq]). A row that saw no key gives 0 and -inf."""
    raise NotImplementedError("HINT: one division per row, and lse is stored as m plus something.")


def largest_square_tile(onchip_bytes: int, d: int, itemsize: int) -> int:
    """Largest t such that a t-by-t tile fits on chip, or 0 if t = 1 does not fit.

    On chip at the same time: Q tile (t*d), K tile (t*d), V tile (t*d),
    accumulator (t*d), scores (t*t), and m and l (2*t). Each element takes
    itemsize bytes.
    """
    raise NotImplementedError("HINT: count the elements as a function of t, then search or solve.")


def dense_traffic_bytes(batch, heads, nq, nk, d, itemsize, tile_q) -> tuple[int, int]:
    """Predict (reference, tiled) slow-memory bytes for unmasked attention.

    Must equal what Meter counts for reference_attention and tiled_attention.
    Use it to write your prediction before you run the experiment.
    """
    raise NotImplementedError("HINT: how many times is each K and V row loaded when Q is cut into tiles?")


def tiled_attention(q, k, v, *, tile_q: int, tile_k: int, causal=False, kv_lengths=None, meter=None):
    """Same contract and return value as reference_attention, without storing S or P.

    For each batch item and query head: read one Q tile, stream the K and V tiles
    past it, then write one O tile. Report every slow-memory access to meter with
    the labels "Q", "K", "V", "O". A key tile that no query in the current query
    tile can see must not be read. The last tile may be short.
    """
    raise NotImplementedError("HINT: write the loops first and compare with reference_attention on one head.")
