"""Transducer lattice, dense, tiled and pruned (Lesson 5.4). You write the TODOs.

Shapes: B batch, T encoder frames, U target tokens, V classes INCLUDING blank, d model width.
`enc` is (B, T, d). `pred` is (B, U + 1, d): position u has seen u tokens.
`joiner(a, b)` broadcasts two (..., d) tensors to logits (..., V).
A *lattice* is a pair of log-probability tensors without the V axis:
    blank_lp (B, T, U + 1)   ln P(blank | t, u)
    token_lp (B, T, U)       ln P(targets[u] | t, u), the token that leads from u to u + 1
"""
from __future__ import annotations

NEG = -1e30        # stands for ln 0. Real infinities give NaN gradients in logaddexp.


def n_alignments(t: int, u: int) -> int:
    """How many alignments a transducer sums over."""
    raise NotImplementedError("HINT: the last step is always a blank. Order the others.")


def joint_bytes(batch: int, t: int, positions: int, classes: int, bytes_per_value: int = 4) -> int:
    """Bytes of the logits when `positions` label positions are evaluated per frame."""
    raise NotImplementedError("HINT: dense uses U + 1 positions, pruned uses s_range.")


def batch_joint_bytes(lengths, classes: int, bytes_per_value: int = 4) -> int:
    """Dense logits of one padded batch. lengths: list of (T, U) per utterance."""
    raise NotImplementedError("HINT: the longest T and the longest U may come from different utterances.")


def dense_lattice(joiner, enc, pred, targets, blank: int):
    """(blank_lp, token_lp) from the full (B, T, U + 1, V) joint. targets is (B, U), long."""
    raise NotImplementedError("HINT: normalise over V first, then keep two numbers per node.")


def tiled_lattice(joiner, enc, pred, targets, blank: int, frames_per_tile: int):
    """The same numbers and gradients as dense_lattice, but no more than one tile of V-wide
    logits is alive at a time, also in backward."""
    raise NotImplementedError("HINT: torch.utils.checkpoint recomputes a function in backward "
                              "instead of storing its insides. What should be inside?")


def lattice_loss(blank_lp, token_lp, t_lens, u_lens):
    """-ln P(y | x) per utterance, shape (B,), differentiable.

    t_lens, u_lens: true lengths (long, B). Padding must not change the result.
    +inf where no path has a probability above ln 0 (values near NEG).
    Nodes with t + u = n depend only on nodes with t + u = n - 1, so T + U vector steps are
    enough. Plain loops over t and u are also correct, but slow in the experiments.
    """
    raise NotImplementedError("HINT: where does the path of utterance i end: at the padded corner or at its own?")


def simple_lattice(am, lm, targets, blank: int):
    """Lattice of the additive joiner: logits(t, u, v) = am(t, v) + lm(u, v).

    am (B, T, V), lm (B, U + 1, V). Must not build a tensor with T, U and V together.
    """
    raise NotImplementedError("HINT: the sum over v of exp(am + lm) is a matrix product.")


def prune_starts(occupancy, s_range: int):
    """First kept label position per frame for ONE utterance: an int array of length T.

    occupancy (T, U + 1): how much the simple loss uses each node, not negative.
    Frame t keeps positions starts[t] ... starts[t] + s_range - 1. Prefer the window with the most
    occupancy, subject to these rules, which keep a path alive:
      starts[0] = 0;  starts[T-1] = U + 1 - s_range;  starts never fall;
      neighbouring windows share at least one position.
    s_range >= U + 1: all zeros. ValueError when the rules cannot be met.
    """
    raise NotImplementedError("HINT: how far may a start move per frame if windows must overlap? "
                              "Fix violations once from the left and once from the right.")


def pruned_lattice(joiner, enc, pred, targets, starts, s_range: int, blank: int):
    """Full-size lattice with NEG outside the windows. starts is (B, T), long.

    The joiner may only see (B, T, min(s_range, U + 1), d) inputs.
    """
    raise NotImplementedError("HINT: gather the prediction states, score the window, scatter two numbers per node.")
