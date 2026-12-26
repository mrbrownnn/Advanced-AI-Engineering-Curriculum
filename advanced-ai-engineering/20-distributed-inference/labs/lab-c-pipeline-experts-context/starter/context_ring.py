"""Context parallelism: blocks travel around a ring of ranks (Lesson 20.4). You write this file.

The sequence is split into n equal blocks, one per rank. In round 0 a rank works on its own
block. Then it needs the block that its left neighbour had in the round before. It can pass a
block on and compute with it at the same time. Every rank works on every block, n rounds.
Times are in milliseconds.
"""
from __future__ import annotations


def exchange_ms(block_tokens: int, bytes_per_token: float, bandwidth: float, setup_ms: float) -> float:
    """Time to send one block to the next rank. bandwidth is in bytes per second."""
    raise NotImplementedError("HINT: seconds or milliseconds?")


def compute_ms(block_tokens: int, tokens2_per_s: float) -> float:
    """Attention of one query block against one key block. Work grows with the number of pairs."""
    raise NotImplementedError("HINT: a block of twice the length has four times the pairs.")


def ring_elapsed(n: int, compute: float, exchange: float) -> float:
    """Predicted elapsed time when all ranks and rounds are equal."""
    raise NotImplementedError("HINT: n rounds of work, but how many exchanges? Which of the two sets the pace?")


def simulate_context_ring(n: int, compute, exchange: float) -> dict:
    """Event timing without the formula. compute(rank, round) -> ms.

    have[r][k] is the time when rank r holds the block of round k (have[r][0] = 0).
    - Rank r starts round k when it holds that block and has finished round k-1.
    - Rank r starts to send the block of round k as soon as it holds it and its link is free. A
      link carries one block at a time. The block arrives `exchange` ms later at rank (r+1) % n.
    Return elapsed_ms (last rank done) and stall_ms: per rank, the total time between two rounds
    in which it had no block to work on. This is the exchange time that compute did not hide.
    """
    raise NotImplementedError("HINT: go round by round. All arrivals of round k depend only on round k-1.")
