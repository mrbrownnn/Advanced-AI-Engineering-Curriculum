"""Encoder FLOPs and honest timing (Lesson 1.6). One multiply-add is 2 FLOPs.

You write the bodies. `n` counts tokens, `dim` is the width D. The MLP is 4D wide.
"""
from __future__ import annotations

import time


def block_flops(n, dim):
    """(linear, attention) FLOPs of one block. Ignore softmax, norms, biases and activations."""
    raise NotImplementedError("HINT: Lesson 1.6, steps 1 to 5. Only one of the two parts is quadratic in n.")


def encoder_flops(n, dim, depth, prefix=0):
    """All blocks. `prefix` tokens (CLS, registers) are tokens like the others."""
    raise NotImplementedError("HINT: add the prefix to n BEFORE you compute, not after.")


def attention_share(n, dim):
    """Attention FLOPs divided by all FLOPs of a block, between 0 and 1."""
    raise NotImplementedError("HINT: the lesson gives attention / linear. This is attention / total.")


def crossover(dim, patch):
    """(tokens, image side in px) at which attention and linear FLOPs are equal. The side is not rounded."""
    raise NotImplementedError("HINT: set the ratio N / 6D to 1. Tokens sit on a square grid.")


def time_runs(fn, repeats=20, warmup=3, clock=time.perf_counter):
    """`repeats` durations in seconds of fn(). The `warmup` calls come first and are not recorded.

    Read the clock directly before and directly after each recorded call, and nowhere else.
    """
    raise NotImplementedError("HINT: the tests pass a fake clock and count how often you read it.")


def summarize(times):
    """{"median": ..., "iqr": 75th minus 25th percentile}, NumPy's default percentiles."""
    raise NotImplementedError("HINT: one slow run on a shared machine must not move the result.")


def time_exponents(flops, medians):
    """For each pair of neighbours: log(time ratio) / log(FLOP ratio).

    1.0: time grows exactly like FLOPs. Below 1.0: time grows more slowly.
    """
    raise NotImplementedError("HINT: a slope on log-log axes, one per step.")


def find_mixed_conditions(rows, keys=("backend", "dtype", "batch", "threads")):
    """The keys whose value is not the same in all rows (dicts), in the order of `keys`."""
    raise NotImplementedError("HINT: a curve over resolution is only valid when this list is empty.")
