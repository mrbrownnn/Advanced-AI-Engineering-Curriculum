"""Price one attempt, and model what a gateway would log for it.

The zero-cost paths and the order of modifiers follow the description in Lesson
22.3. This is a teaching model of that description, not the library's code.
"""
from __future__ import annotations

from decimal import Decimal

from records import Attempt, PriceEntry, Usage

MTOK = Decimal(1_000_000)


def price_usage(usage: Usage, entry: PriceEntry) -> Decimal:
    """USD for one usage block under one price entry.

    Contract:
    - each disjoint class is multiplied by its own USD/MTok rate;
    - if prompt tokens (all input classes) are STRICTLY above threshold_tokens,
      every rate comes from `entry.above`, not only the excess tokens;
    - a missing cache read/write rate (None) resolves to that tier's input rate;
    - then regional uplift, then discount (1 - d), then margin (1 + m).
    Returns an exact Decimal; do not convert through float and do not round.
    """
    raise NotImplementedError("HINT: which tier applies is decided once, from the whole prompt")


def gateway_estimate(attempt: Attempt, price_map: dict[str, PriceEntry]) -> tuple[Decimal, str]:
    """(USD logged by the gateway, reason).

    reason is one of, checked in this order:
    "gateway_cache_hit"  logs 0;
    "failed_no_usage"    status != "ok" and no partial usage was stashed: logs 0;
    "unpriced_model"     model missing from the price map: logs 0 (no exception);
    "priced"             price_usage under the map entry.
    """
    raise NotImplementedError("HINT: a logged zero is not the same claim as 'the provider billed zero'")
