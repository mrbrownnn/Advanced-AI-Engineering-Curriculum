from dataclasses import replace
from decimal import Decimal as D

import pytest
from ledger import Ledger
from reconcile import CAUSES, economics, reconcile
from records import Attempt, InvoiceLine, PriceEntry, Rates, Task, Usage
from workload import CLEAN, LATENCY_SLO_S, Knobs, make_workload


def run(knobs):
    w = make_workload(knobs)
    led = Ledger(LATENCY_SLO_S)
    for t in w.tasks:
        led.offer(t)
    for a in w.attempts:
        led.record(a)
    return w, led, reconcile(led, w.invoice, w.price_map)


def test_lesson_22_1_worked_example():
    led = Ledger(8.0)
    price = {"m": PriceEntry(Rates(D(6), D(0)))}
    invoice, n = [], 0
    retried = 10051 - 9200
    for i in range(10000):
        led.offer(Task(str(i), admitted=i < 9200))
        if i >= 9200:
            continue
        for k in range(2 if i < retried else 1):
            last = k == (1 if i < retried else 0)
            n += 1
            led.record(Attempt(str(n), str(i), "m", Usage(1000), "ok" if last else "error", 1.0,
                               correct=(i < 8529) if last else None,
                               partial_usage_recorded=True))
            invoice.append(InvoiceLine(str(n), D("0.006")))
    rec = reconcile(led, invoice, price)
    e = economics(led, rec)
    assert rec.invoice_total == D("60.306") and rec.residual == 0, "HINT: every billed attempt counts"
    assert float(e["per_success"]) == pytest.approx(0.00707, abs=5e-6), "HINT: spend over successful tasks"
    assert float(e["per_offered"]) == pytest.approx(0.00603, abs=5e-6), "HINT: rejected tasks were offered"
    factored = e["per_billed_attempt"] * D(e["billed_per_accepted"]) * D(e["accepted_per_success"])
    assert float(factored) == pytest.approx(float(e["per_success"])), "HINT: three factors telescope"


def test_clean_workload_matches_exactly():
    _, led, rec = run(CLEAN)
    e = economics(led, rec)
    assert rec.residual == 0 and rec.join_completeness == 1.0, "HINT: nothing differs, so nothing to explain"
    assert e["per_success"] == e["per_call_gateway"], "HINT: one call per task, all succeed"


@pytest.mark.parametrize("field,value,cause", [
    ("unpriced_share", 0.2, "unpriced_model"), ("lost_log_share", 0.2, "missing_attempt"),
    ("window_slip_share", 0.2, "not_in_window"), ("contract_discount", D("0.3"), "rate_mismatch"),
    ("fee_usd", D("1.5"), "non_usage_fee"),
])
def test_one_defect_lands_in_one_cause(field, value, cause):
    knobs = replace(CLEAN, **{field: value})
    _, _, rec = run(knobs)
    assert set(rec.by_cause) == set(CAUSES)
    assert rec.by_cause[cause] == rec.residual != 0, f"HINT: with only {field} on, where is the money?"
    assert rec.unexplained == 0


def test_failed_streams_are_explained():
    _, _, rec = run(replace(CLEAN, p_fail=0.3, retry_cap=3, partial_share=1.0, partial_recorded=0.0))
    assert rec.by_cause["failed_no_usage"] == rec.residual > 0, "HINT: billed, but logged as zero"


def test_signs_and_join_completeness():
    w, _, rec = run(replace(CLEAN, window_slip_share=0.2))
    assert rec.by_cause["not_in_window"] < 0, "HINT: residual is invoice minus gateway"
    w, _, rec = run(replace(CLEAN, lost_log_share=0.2))
    joined = sum(1 for a in w.invoice if a.attempt_id in {x.attempt_id for x in w.attempts})
    assert rec.join_completeness == pytest.approx(joined / len(w.invoice)), "HINT: share of billed lines"


def test_adjustment_stays_unexplained_and_split_lines_add():
    w, led, rec = run(replace(CLEAN, adjustment_usd=D("-0.02")))
    assert rec.unexplained == D("-0.02"), "HINT: do not invent a cause for an unlabelled line"
    half = w.invoice[0].amount / 2
    split = [replace(w.invoice[0], amount=half)] * 2 + w.invoice[1:]
    rec2 = reconcile(led, split, w.price_map)
    assert rec2.residual == rec.residual and rec2.by_cause["rate_mismatch"] == 0, \
        "HINT: one request can have several invoice lines"


def test_default_workload_conserves_money():
    w, led, rec = run(Knobs())
    assert rec.residual == rec.invoice_total - rec.gateway_total
    assert sum(rec.by_cause.values()) + rec.unexplained == rec.residual, "HINT: causes must not overlap"
    assert rec.unexplained == 0
    assert rec.billed_attempts == sum(1 for l in w.invoice if l.kind == "usage" and l.amount > 0)


def test_zero_successes_give_none():
    _, led, rec = run(replace(CLEAN, invalid_rate=1.0))
    assert economics(led, rec)["per_success"] is None, "HINT: report counts, not zero or infinity"
