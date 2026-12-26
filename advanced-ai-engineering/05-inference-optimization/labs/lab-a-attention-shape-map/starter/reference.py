"""Provided. The trusted attention path and the byte meter. Not part of the exercise.

Shapes used everywhere in this lab:
    q      [batch, q_heads,  Nq, d]
    k, v   [batch, kv_heads, Nk, d]    q_heads must be a multiple of kv_heads
Query head h reads KV head h // (q_heads // kv_heads) (GQA; MQA when kv_heads == 1).
"""
from __future__ import annotations

from collections import Counter

import numpy as np


class Meter:
    """Counts bytes that cross the slow-memory boundary, by label.

    This is a model of HBM traffic, not a hardware counter. A path only gets
    credit for traffic it reports, so report every slow-memory access.
    """

    def __init__(self):
        self.reads: Counter = Counter()
        self.writes: Counter = Counter()

    def read(self, label: str, array: np.ndarray) -> np.ndarray:
        self.reads[label] += array.nbytes
        return array

    def write(self, label: str, array: np.ndarray) -> np.ndarray:
        self.writes[label] += array.nbytes
        return array

    @property
    def total(self) -> int:
        return sum(self.reads.values()) + sum(self.writes.values())


def visible(nq: int, nk: int, causal: bool, kv_length: int) -> np.ndarray:
    """Boolean [nq, nk]: may query i read key j?

    Causal queries are the LAST nq positions of the nk keys (a KV cache holds the
    earlier ones), so query i sees keys 0 .. i + nk - nq. Keys at or beyond
    kv_length are padding and are never visible.
    """
    j = np.arange(nk)[None, :]
    ok = np.broadcast_to(j < kv_length, (nq, nk))
    if causal:
        ok = ok & (j <= np.arange(nq)[:, None] + nk - nq)
    return ok


def reference_attention(q, k, v, *, causal=False, kv_lengths=None, meter=None):
    """Direct attention that stores S and P in slow memory. Returns (output, lse).

    lse[b, h, i] is log(sum_j exp(s_ij)) over visible keys. A query with no
    visible key gets output 0 and lse -inf.
    """
    meter = meter or Meter()
    batch, heads, nq, d = q.shape
    nk, ratio = k.shape[2], heads // k.shape[1]
    out = np.zeros_like(q)
    lse = np.full((batch, heads, nq), -np.inf, dtype=q.dtype)
    for b in range(batch):
        length = nk if kv_lengths is None else kv_lengths[b]
        ok = visible(nq, nk, causal, length)
        for h in range(heads):
            qh = meter.read("Q", q[b, h])
            kh = meter.read("K", k[b, h // ratio])
            s = qh @ kh.T / np.asarray(np.sqrt(d), dtype=q.dtype)
            s = np.where(ok, s, -np.inf).astype(q.dtype)
            meter.write("S", s)
            meter.read("S", s)
            top = s.max(axis=1, keepdims=True)
            some = np.isfinite(top[:, 0])
            p = np.zeros_like(s)
            e = np.exp(s[some] - top[some])
            norm = e.sum(axis=1, keepdims=True)
            p[some] = e / norm
            lse[b, h, some] = top[some, 0] + np.log(norm[:, 0])
            meter.write("P", p)
            meter.read("P", p)
            out[b, h] = p @ meter.read("V", v[b, h // ratio])
            meter.write("O", out[b, h])
    return out, lse
