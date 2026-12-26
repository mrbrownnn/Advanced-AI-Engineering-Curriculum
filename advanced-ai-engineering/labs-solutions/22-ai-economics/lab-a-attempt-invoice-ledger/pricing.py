"""Price one attempt, and model what a gateway would log for it."""
from __future__ import annotations

from decimal import Decimal

from records import Attempt, PriceEntry, Usage

MTOK = Decimal(1_000_000)


def price_usage(usage: Usage, entry: PriceEntry) -> Decimal:
    rates = entry.rates
    if (entry.threshold_tokens is not None and entry.above is not None
            and usage.prompt_tokens > entry.threshold_tokens):
        rates = entry.above

    def rate(value):
        return rates.input if value is None else value

    base = (usage.uncached_input * rates.input
            + usage.cache_write_5m * rate(rates.cache_write_5m)
            + usage.cache_write_1h * rate(rates.cache_write_1h)
            + usage.cache_read * rate(rates.cache_read)
            + usage.output * rates.output) / MTOK
    return base * entry.uplift * (1 - entry.discount) * (1 + entry.margin)


def gateway_estimate(attempt: Attempt, price_map: dict[str, PriceEntry]) -> tuple[Decimal, str]:
    if attempt.gateway_cache_hit:
        return Decimal(0), "gateway_cache_hit"
    if attempt.status != "ok" and not attempt.partial_usage_recorded:
        return Decimal(0), "failed_no_usage"
    entry = price_map.get(attempt.model)
    if entry is None:
        return Decimal(0), "unpriced_model"
    return price_usage(attempt.usage, entry), "priced"
