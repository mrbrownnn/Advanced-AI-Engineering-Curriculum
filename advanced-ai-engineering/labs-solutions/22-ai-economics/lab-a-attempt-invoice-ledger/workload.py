"""Seeded synthetic traffic and the provider's bill for it. Provided plumbing.

Every price is SYNTHETIC. `price_map` is what the gateway believes; `invoice` is
what the fake provider charges. Your code must explain the difference using only
the ledger records, the invoice lines and the gateway's map.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from decimal import Decimal as D

from records import Attempt, InvoiceLine, PriceEntry, PriceSnapshot, Rates, Task, Usage

LATENCY_SLO_S = 8.0


@dataclass(frozen=True)
class Knobs:
    n_offered: int = 2000
    seed: int = 22
    retry_cap: int = 3              # maximum attempts per accepted task
    rejection_rate: float = 0.08
    p_fail: float = 0.08            # chance one attempt fails
    correlation: float = 0.0        # chance a failure repeats deterministically on retry
    partial_share: float = 0.5      # failures that are interrupted streams with usage
    partial_recorded: float = 0.5   # interrupted streams whose usage the gateway stashed
    unpriced_share: float = 0.05    # traffic on a model missing from the map
    cache_hit_share: float = 0.05   # gateway-cache hits (no provider request)
    invalid_rate: float = 0.05      # completed but wrong
    lost_log_share: float = 0.01    # billed requests the ledger never received
    window_slip_share: float = 0.01  # requests billed in the next invoice window
    contract_discount: D = D("0")   # negotiated discount the gateway map does not know
    fee_usd: D = D("0.05")          # non-usage charge on the invoice
    adjustment_usd: D = D("0")      # unlabelled credit/debit line
    latency_scale: float = 1.0      # multiplies every attempt's duration


CLEAN = Knobs(retry_cap=1, rejection_rate=0.0, p_fail=0.0, unpriced_share=0.0,
              cache_hit_share=0.0, invalid_rate=0.0, lost_log_share=0.0,
              window_slip_share=0.0, fee_usd=D("0"), latency_scale=0.1)

_LIST = Rates(input=D("2.4"), output=D("12"), cache_write_5m=D("3"),
              cache_write_1h=D("4.8"), cache_read=D("0.24"))
PRICE_MAP = PriceSnapshot(url="synthetic://price-sheet", accessed="2026-10-01",
                          entries={"model-s": PriceEntry(_LIST)})


@dataclass(frozen=True)
class Workload:
    tasks: list
    attempts: list
    invoice: list
    price_map: dict


def _bill(u: Usage, discount: D) -> D:
    tokens_x_rate = sum(n * r for n, r in (
        (u.uncached_input, _LIST.input), (u.cache_write_5m, _LIST.cache_write_5m),
        (u.cache_write_1h, _LIST.cache_write_1h), (u.cache_read, _LIST.cache_read),
        (u.output, _LIST.output)))
    return tokens_x_rate / D(1_000_000) * (1 - discount)


def make_workload(knobs: Knobs = Knobs()) -> Workload:
    tasks, attempts, invoice = [], [], []
    for i in range(knobs.n_offered):
        # One stream per task, so changing one knob leaves other tasks' draws alone.
        rng = random.Random(knobs.seed * 1_000_003 + i)
        task = Task(f"t{i}", admitted=rng.random() >= knobs.rejection_rate)
        tasks.append(task)
        model = "model-x" if rng.random() < knobs.unpriced_share else "model-s"
        hit = rng.random() < knobs.cache_hit_share
        correct = rng.random() >= knobs.invalid_rate
        usage = Usage(uncached_input=rng.randint(200, 1200), cache_read=rng.randint(0, 1500),
                      cache_write_5m=rng.choice((0, 0, 0, 800)), output=rng.randint(100, 500))
        if not task.admitted:
            continue
        clock, stuck = 0.0, False
        for k in range(knobs.retry_cap):
            fail_draw, kind_draw, stash_draw, corr_draw, lost, slip = (rng.random() for _ in range(6))
            clock += knobs.latency_scale * rng.lognormvariate(0.7, 0.6)
            failed = not hit and (stuck or fail_draw < knobs.p_fail)
            row = Attempt(f"t{i}-a{k}", task.task_id, model, usage, "ok", clock,
                          correct=correct, gateway_cache_hit=hit)
            if failed:
                if kind_draw < knobs.partial_share:
                    partial = replace(usage, output=usage.output // 3)
                    row = replace(row, status="interrupted", correct=None, usage=partial,
                                  partial_usage_recorded=stash_draw < knobs.partial_recorded)
                else:
                    row = replace(row, status="error", correct=None, usage=Usage())
                stuck = stuck or corr_draw < knobs.correlation
            if lost >= knobs.lost_log_share:
                attempts.append(row)
            if not hit and slip >= knobs.window_slip_share:
                invoice.append(InvoiceLine(row.attempt_id, _bill(row.usage, knobs.contract_discount)))
            if not failed:
                break
    if knobs.fee_usd:
        invoice.append(InvoiceLine(None, knobs.fee_usd, "fee"))
    if knobs.adjustment_usd:
        invoice.append(InvoiceLine(None, knobs.adjustment_usd, "adjustment"))
    return Workload(tasks, attempts, invoice, dict(PRICE_MAP.entries))
