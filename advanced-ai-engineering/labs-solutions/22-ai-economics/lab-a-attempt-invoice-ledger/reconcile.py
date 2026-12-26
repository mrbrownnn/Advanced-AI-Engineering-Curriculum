"""Join gateway estimates to the invoice and explain the residual."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ledger import Ledger
from pricing import gateway_estimate
from records import InvoiceLine, PriceEntry

CAUSES = ("non_usage_fee", "missing_attempt", "not_in_window", "failed_no_usage",
          "unpriced_model", "gateway_cache_hit", "rate_mismatch")


@dataclass(frozen=True)
class Reconciliation:
    gateway_total: Decimal
    invoice_total: Decimal
    residual: Decimal
    by_cause: dict[str, Decimal]
    unexplained: Decimal
    join_completeness: float
    billed_attempts: int


def reconcile(ledger: Ledger, invoice: list[InvoiceLine],
              price_map: dict[str, PriceEntry]) -> Reconciliation:
    by_cause = {c: Decimal(0) for c in CAUSES}
    billed: dict[str, Decimal] = {}
    invoice_total = Decimal(0)
    usage_lines = joined_lines = 0
    for line in invoice:
        invoice_total += line.amount
        if line.kind == "fee":
            by_cause["non_usage_fee"] += line.amount
        elif line.kind == "usage":
            usage_lines += 1
            if line.attempt_id is not None and ledger.has_attempt(line.attempt_id):
                joined_lines += 1
                billed[line.attempt_id] = billed.get(line.attempt_id, Decimal(0)) + line.amount
            else:
                by_cause["missing_attempt"] += line.amount

    gateway_total = Decimal(0)
    for attempt in ledger.attempts():
        estimate, reason = gateway_estimate(attempt, price_map)
        gateway_total += estimate
        if attempt.attempt_id not in billed:
            by_cause["not_in_window"] -= estimate
            continue
        gap = billed[attempt.attempt_id] - estimate
        by_cause["rate_mismatch" if reason == "priced" else reason] += gap

    residual = invoice_total - gateway_total
    return Reconciliation(
        gateway_total=gateway_total, invoice_total=invoice_total, residual=residual,
        by_cause=by_cause, unexplained=residual - sum(by_cause.values()),
        join_completeness=joined_lines / usage_lines if usage_lines else 1.0,
        billed_attempts=sum(1 for l in invoice if l.kind == "usage" and l.amount > 0),
    )


def economics(ledger: Ledger, rec: Reconciliation) -> dict:
    c = ledger.counts()

    def per(money, n):
        return money / n if n else None

    return {
        "per_call_gateway": per(rec.gateway_total, c["attempts"]),
        "per_offered": per(rec.invoice_total, c["offered"]),
        "per_accepted": per(rec.invoice_total, c["accepted"]),
        "per_billed_attempt": per(rec.invoice_total, rec.billed_attempts),
        "per_success": per(rec.invoice_total, c["success"]),
        "billed_per_accepted": per(rec.billed_attempts, c["accepted"]),
        "accepted_per_success": per(c["accepted"], c["success"]),
    }
