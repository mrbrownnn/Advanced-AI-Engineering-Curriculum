"""Ledger record types. Provided; nothing to implement here.

All money is decimal.Decimal US dollars. All prices are SYNTHETIC.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(frozen=True)
class Usage:
    """Token counts in DISJOINT classes: a token appears in exactly one field."""
    uncached_input: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    cache_read: int = 0
    output: int = 0

    @property
    def prompt_tokens(self) -> int:
        return self.uncached_input + self.cache_write_5m + self.cache_write_1h + self.cache_read


@dataclass(frozen=True)
class Rates:
    """USD per million tokens (MTok). None means the price map has no such rate."""
    input: Decimal
    output: Decimal
    cache_write_5m: Decimal | None = None
    cache_write_1h: Decimal | None = None
    cache_read: Decimal | None = None


@dataclass(frozen=True)
class PriceEntry:
    rates: Rates
    threshold_tokens: int | None = None   # tier switch on prompt tokens
    above: Rates | None = None            # rates used above the threshold
    uplift: Decimal = Decimal(1)          # regional multiplier
    discount: Decimal = Decimal(0)        # fraction taken off
    margin: Decimal = Decimal(0)          # fraction added after the discount


@dataclass(frozen=True)
class PriceSnapshot:
    url: str
    accessed: str                         # ISO date; a snapshot, not a current price
    entries: dict[str, PriceEntry] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    task_id: str
    admitted: bool


@dataclass(frozen=True)
class Attempt:
    """One physical execution. Retries are new rows, never edits."""
    attempt_id: str
    task_id: str
    model: str
    usage: Usage
    status: str                           # "ok" | "error" | "interrupted"
    latency_s: float                      # from task offer to the end of this attempt
    correct: bool | None = None           # graded quality; None unless status == "ok"
    policy_ok: bool = True
    partial_usage_recorded: bool = False  # gateway stashed usage of a failed stream
    gateway_cache_hit: bool = False       # served from the gateway's own cache


@dataclass(frozen=True)
class InvoiceLine:
    attempt_id: str | None                # provider request id; None on fees/adjustments
    amount: Decimal
    kind: str = "usage"                   # "usage" | "fee" | "adjustment"
