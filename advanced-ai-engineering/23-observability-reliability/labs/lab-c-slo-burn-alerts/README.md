# LAB C — Offered SLI and Burn-Alert Fault Library

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 23.3, 23.4, 23.6).

## Situation

You own the pager for a service with a 99% offered-availability SLO over 30 days. Six
things can go wrong: provider errors, timeouts, rejections, stalls, a lossy exporter, and a
silent quality regression. Which signal shows each one, how long until you are paged, and
how much budget is gone by then?

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_alerts.py`. Derive the 1-hour page
time for a 30% error ratio. For each fault, predict which SLI pages and whether it pages
within 20% of that derived time.

## What to build (`starter/`)

- `ledger.py`: the Lesson 23.3 denominator views and the per-minute SLIs.
- `alerts.py`: burn arithmetic, a multiwindow evaluator, and scoring of a firing series.

`fixtures/faults.py` (provided) simulates the service and the fault schedule. Read its
docstring: events are counted in the minute they happen.

## Coverage of §06

Faults, traffic volume and shape; alert time, budget at detection, precision, recall, reset
time, completeness. It has two tiers (1 h/5 min and 6 h/30 min); the 3-day ticket tier is
not simulated. Evaluation and notification delay are zero. No real alerting system runs.

## BREAK

1. Page on `span_success` instead of `offered`. Which faults vanish?
2. **Planted bug.** `starter/bugged_alerts.py` pages correctly in every steady-traffic
   scenario. It has one real bug. Find it by measurement: run
   `python experiments/run_alerts.py --bugged`, compare its pages with what the ledger
   counts say, and narrow down the window that disagrees. Fix it in place. (The experiment
   takes everything except `evaluate` from your `alerts.py`, so finish that first.)
   `tests/test_break.py` turns green once it is right.
3. Write a policy for a tenant with 30 requests per hour. `min_events` is one tool; say what
   it costs you during a real outage.

## Run

```bash
cd 23-observability-reliability/labs/lab-c-slo-burn-alerts
python -m pytest tests -q
python experiments/run_alerts.py            # results/<stamp>-alerts/
python experiments/run_alerts.py --bugged
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` directories you cite.
