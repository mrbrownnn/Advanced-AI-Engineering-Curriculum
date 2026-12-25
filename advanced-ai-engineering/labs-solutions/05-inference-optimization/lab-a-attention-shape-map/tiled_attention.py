"""Reference: tiled exact attention with online softmax (Lesson 5.1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reference import Meter, visible


@dataclass
class State:
    m: np.ndarray
    l: np.ndarray
    acc: np.ndarray


def init_state(nq, d, dtype):
    return State(np.full(nq, -np.inf, dtype), np.zeros(nq, dtype), np.zeros((nq, d), dtype))


def update(state, scores, values):
    m = np.maximum(state.m, scores.max(axis=1))
    seen = np.isfinite(m)
    base = np.where(seen, m, 0).astype(m.dtype)     # rows with no key yet: avoid inf - inf
    alpha = np.exp(state.m - base)                  # exp(-inf) = 0 on the first tile
    p = np.exp(scores - base[:, None])              # masked keys contribute exp(-inf) = 0
    return State(m, alpha * state.l + p.sum(axis=1), alpha[:, None] * state.acc + p @ values)


def finalize(state):
    out = np.zeros_like(state.acc)
    lse = np.full_like(state.m, -np.inf)
    seen = state.l > 0
    out[seen] = state.acc[seen] / state.l[seen, None]
    lse[seen] = state.m[seen] + np.log(state.l[seen])
    return out, lse


def largest_square_tile(onchip_bytes, d, itemsize):
    t = 0
    while ((t + 1) ** 2 + (4 * d + 2) * (t + 1)) * itemsize <= onchip_bytes:
        t += 1
    return t


def dense_traffic_bytes(batch, heads, nq, nk, d, itemsize, tile_q):
    q_tiles = -(-nq // tile_q)
    per_head_ref = 2 * nq * d + 2 * nk * d + 4 * nq * nk
    per_head_tiled = 2 * nq * d + q_tiles * 2 * nk * d
    scale = batch * heads * itemsize
    return per_head_ref * scale, per_head_tiled * scale


def tiled_attention(q, k, v, *, tile_q, tile_k, causal=False, kv_lengths=None, meter=None):
    meter = meter or Meter()
    batch, heads, nq, d = q.shape
    nk, ratio = k.shape[2], heads // k.shape[1]
    root = np.asarray(np.sqrt(d), dtype=q.dtype)
    out = np.zeros_like(q)
    lse = np.full((batch, heads, nq), -np.inf, dtype=q.dtype)
    for b in range(batch):
        ok = visible(nq, nk, causal, nk if kv_lengths is None else kv_lengths[b])
        for h in range(heads):
            for i in range(0, nq, tile_q):
                rows = slice(i, min(i + tile_q, nq))
                qt = meter.read("Q", q[b, h, rows])
                state = init_state(len(qt), d, q.dtype)
                for j in range(0, nk, tile_k):
                    cols = slice(j, min(j + tile_k, nk))
                    see = ok[rows, cols]
                    if not see.any():
                        continue
                    kt = meter.read("K", k[b, h // ratio, cols])
                    vt = meter.read("V", v[b, h // ratio, cols])
                    s = np.where(see, qt @ kt.T / root, -np.inf).astype(q.dtype)
                    state = update(state, s, vt)
                out[b, h, rows], lse[b, h, rows] = finalize(state)
                meter.write("O", out[b, h, rows])
    return out, lse
