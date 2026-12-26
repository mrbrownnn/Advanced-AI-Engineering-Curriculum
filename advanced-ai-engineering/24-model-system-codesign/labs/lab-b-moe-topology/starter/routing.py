"""Top-k routing with a node limit (Lesson 24.4). You write this file."""
from __future__ import annotations

import numpy as np


def choose_experts(scores: np.ndarray, on_node: np.ndarray, k: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Pick k different experts per token from at most `limit` nodes.

    scores: [tokens, experts]. on_node: [nodes, experts] bool, an expert may be on several nodes.
    Returns (chosen [tokens, k] expert ids, allowed [tokens, nodes] bool).

    This lab's rule:
      1. A node's value for a token is the sum of its q best expert scores, q = ceil(k / limit).
      2. Allow the `limit` nodes with the highest value.
      3. Take the k best experts among those held by an allowed node.
    With limit >= nodes every node is allowed and the rule is plain top-k.
    Raise ValueError if a node holds fewer than q experts.
    """
    raise NotImplementedError("HINT: mask the experts a node does not hold with -inf, then sort per node.")
