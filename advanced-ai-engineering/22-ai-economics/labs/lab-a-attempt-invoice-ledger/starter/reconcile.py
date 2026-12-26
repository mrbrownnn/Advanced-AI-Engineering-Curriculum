"""Join gateway estimates to the invoice and explain the residual (Lesson 22.3)."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ledger import Ledger
from records import InvoiceLine, PriceEntry

CAUSES = ("non_usage_fee",      # invoice lines of kind "fee"
          "missing_attempt",    # usage billed for a request the ledger never saw
          "not_in_window",      # ledger attempt with an estimate but no line here (negative)
          "failed_no_usage",    # billed - logged, where the gateway reason was this
          "unpriced_model",     # same, for this reason
          "gateway_cache_hit",  # same, for this reason
          "rate_mismatch")      # billed - logged on attempts the gateway did price


@dataclass(frozen=True)
class Reconciliation:
    gateway_total: Decimal
    invoice_total: Decimal
    residual: Decimal                 # invoice_total - gateway_total
    by_cause: dict[str, Decimal]      # every key in CAUSES, zero when unused
    unexplained: Decimal              # residual - sum(by_cause); never forced to zero
    join_completeness: float          # share of "usage" lines that match a ledger attempt
    billed_attempts: int              # "usage" lines with amount > 0


def reconcile(ledger: Ledger, invoice: list[InvoiceLine],
              price_map: dict[str, PriceEntry]) -> Reconciliation:
    """Explain invoice minus gateway, one cause per unit of money.

    Invoice lines of kind "adjustment" carry no reason: they stay unexplained.
    One request may appear on more than one usage line.
    With no usage lines, join_completeness is 1.0.
    """
    raise NotImplementedError("HINT: walk both sides; some money exists on only one of them")


def economics(ledger: Ledger, rec: Reconciliation) -> dict:
    """Unit costs for one cohort. A zero denominator gives None, never 0 or inf.

    per_call_gateway      gateway_total / ledger attempts
    per_offered, per_accepted, per_billed_attempt, per_success
                          invoice_total / that population
    billed_per_accepted   billed_attempts / accepted
    accepted_per_success  accepted / successful
    """
    raise NotImplementedError("HINT: name the population under every division")
