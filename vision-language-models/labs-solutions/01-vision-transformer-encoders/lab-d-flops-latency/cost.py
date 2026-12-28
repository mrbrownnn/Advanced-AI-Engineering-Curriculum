"""Encoder FLOPs and honest timing (Lesson 1.6). One multiply-add is 2 FLOPs."""
from __future__ import annotations

import math
import time

import numpy as np


def block_flops(n, dim):
    return 24 * n * dim ** 2, 4 * n ** 2 * dim


def encoder_flops(n, dim, depth, prefix=0):
    return depth * sum(block_flops(n + prefix, dim))


def attention_share(n, dim):
    lin, att = block_flops(n, dim)
    return att / (lin + att)


def crossover(dim, patch):
    n = 6 * dim
    return n, math.sqrt(n) * patch


def time_runs(fn, repeats=20, warmup=3, clock=time.perf_counter):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        start = clock()
        fn()
        out.append(clock() - start)
    return out


def summarize(times):
    q1, median, q3 = np.percentile(times, [25, 50, 75])
    return {"median": float(median), "iqr": float(q3 - q1)}


def time_exponents(flops, medians):
    f, t = np.log(flops), np.log(medians)
    return [float(e) for e in np.diff(t) / np.diff(f)]


def find_mixed_conditions(rows, keys=("backend", "dtype", "batch", "threads")):
    return [k for k in keys if len({r[k] for r in rows}) > 1]
