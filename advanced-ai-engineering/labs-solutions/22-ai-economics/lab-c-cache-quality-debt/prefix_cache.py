"""Exact-prefix cache over fixed-size blocks, plus Lesson 22.4 arithmetic."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CacheUsage:
    read: int
    write: int
    uncached: int


class PrefixCache:
    def __init__(self, ttl_s: float = 300.0, min_tokens: int = 1024, block: int = 16):
        self.ttl_s, self.min_tokens, self.block = ttl_s, min_tokens, block
        self._expires: dict[tuple[int, ...], float] = {}

    def access(self, prompt, breakpoint: int, now: float) -> CacheUsage:
        if not 0 <= breakpoint <= len(prompt):
            raise ValueError("breakpoint outside the prompt")
        if breakpoint < self.min_tokens:
            return CacheUsage(0, 0, len(prompt))
        ends = sorted({*range(self.block, breakpoint + 1, self.block), breakpoint})
        keys = [tuple(prompt[:end]) for end in ends if end >= self.min_tokens]
        read = 0
        for key in keys:
            if self._expires.get(key, -math.inf) >= now:
                read = len(key)
        for key in keys:
            self._expires[key] = now + self.ttl_s
        return CacheUsage(read, breakpoint - read, len(prompt) - breakpoint)


def cost_factor(hit_share: float, write_mult: float, read_mult: float) -> float:
    return (1 - hit_share) * write_mult + hit_share * read_mult


def breakeven_hit_share(write_mult: float, read_mult: float) -> float:
    return (write_mult - 1) / (write_mult - read_mult)


def breakeven_reads(write_mult: float, read_mult: float) -> int:
    return math.floor((write_mult - 1) / (1 - read_mult)) + 1


def poisson_hit_share(mean_gap_s: float, ttl_s: float) -> float:
    return 1 - math.exp(-ttl_s / mean_gap_s)
