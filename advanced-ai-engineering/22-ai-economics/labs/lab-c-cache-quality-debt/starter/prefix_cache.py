"""Exact-prefix cache over fixed-size blocks, plus Lesson 22.4 arithmetic."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CacheUsage:
    """Token counts of one request. read + write + uncached == len(prompt)."""
    read: int
    write: int
    uncached: int


class PrefixCache:
    def __init__(self, ttl_s: float = 300.0, min_tokens: int = 1024, block: int = 16):
        """ttl_s: an entry lives this long after its LAST write or read (age == ttl_s
        is still alive). min_tokens: shorter prefixes are never cached. block:
        prefixes are remembered at every multiple of `block` tokens and at the
        breakpoint itself.
        """
        raise NotImplementedError("HINT: what exact thing identifies a cached prefix?")

    def access(self, prompt, breakpoint: int, now: float) -> CacheUsage:
        """Serve one request whose tokens [0:breakpoint] are cacheable.

        - breakpoint < min_tokens: nothing is read or written; all tokens uncached.
        - read: length of the longest live cached prefix that matches the prompt
          exactly, is at least min_tokens long and ends at or before breakpoint.
        - write: breakpoint - read. uncached: everything after the breakpoint.
        - afterwards every eligible prefix of this request is live and refreshed.
        ValueError if breakpoint is outside the prompt. `now` never goes backwards.
        """
        raise NotImplementedError("HINT: a single differing token changes every longer prefix")


def cost_factor(hit_share: float, write_mult: float, read_mult: float) -> float:
    """Expected prefix cost per request, in units of the uncached prefix cost."""
    raise NotImplementedError("HINT: a miss pays the write premium")


def breakeven_hit_share(write_mult: float, read_mult: float) -> float:
    """Hit share above which the cache is cheaper than no cache."""
    raise NotImplementedError("HINT: solve cost_factor = 1")


def breakeven_reads(write_mult: float, read_mult: float) -> int:
    """Smallest whole number of reads after one write that is STRICTLY cheaper."""
    raise NotImplementedError("HINT: reads come in whole numbers")


def poisson_hit_share(mean_gap_s: float, ttl_s: float) -> float:
    """Predicted hit share with exponential gaps and a TTL refreshed on each hit."""
    raise NotImplementedError("HINT: a hit needs the next gap to be shorter than the TTL")
