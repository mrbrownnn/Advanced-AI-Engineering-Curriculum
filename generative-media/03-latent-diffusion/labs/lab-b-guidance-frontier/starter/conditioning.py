"""How a prompt reaches the latent (Lesson GM3.3). You write this file."""
from __future__ import annotations


def pack_prompt(content, max_length: int, bos: int, eos: int, pad: int):
    """Return (ids, dropped).

    content  token ids of the prompt without start and end tokens
    ids      exactly max_length ids: bos, the content that fits, eos, then padding
    dropped  the content ids that did not fit, in order ([] if all fit)
    A real service must log or reject when `dropped` is not empty.
    """
    raise NotImplementedError("HINT: the start and end tokens use two of the places.")


def cross_attention(z, context, wq, wk, wv):
    """Single-head cross-attention. Return (output [n, d], weights [n, m]).

    z [n, dz] latent positions; context [m, dc] text tokens; wq [dz, d]; wk, wv [dc, d].
    """
    raise NotImplementedError("HINT: who asks and who answers? Each row of weights sums to 1.")
