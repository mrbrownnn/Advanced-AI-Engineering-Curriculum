# LAB D — Powered Canary and State-Aware Rollback

**Hardware**: CPU
**Effort**: 3h (2h implementation, 1h analysis)

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 17.5-17.6, Incident 17.1 steps 3-7).

## The situation

You are rolling a new version out to a small share of traffic. You must say how long
to run it, what stops it, what lets it grow, and how to go back without leaving data
behind that the old version cannot read.

## What to build (`starter/`)

| File | You write |
|---|---|
| `sizing.py` | sample sizes, durations, design effect, latest safe start |
| `canary.py` | bounds, stop rule, ramp gate, looks, session analysis, control comparison |
| `rollback.py` | lossless conversion and a rollback that holds after traffic finishes |

Provided: `traffic.py` (synthetic sessions and a traffic-mix shift) and `system.py`
(a **simulated** service: ticks, sessions, a store, and an old reader that only
understands `order_v3`).

## PREDICT gate

Fill `report.md` §1-2 and commit **before** running `experiments/`.

## Run

```bash
cd 17-harness-evolution/labs/lab-d-canary-rollback
python -m pytest tests -q
python experiments/run_canary.py
```

## BREAK

1. Run the before/after comparison across the traffic-mix shift.
2. `starter/bugged_rollback.py` is the on-call rollback script. Its report looks clean.
   Check whether the store agrees. Find out why and fix that file.
   `tests/test_break.py` stays red until you do.

## What this covers of §06

- Covered in simulation: equal graded-control subsample versus unequal 5%/95% grading,
  horizons, canary and graded fraction (through durations), seeded $\delta$, session
  versus request assignment, fixed versus repeated looks, stop versus ramp, mix shift,
  artifacts, session pinning, quarantine, ledger.
- You do yourself: the **refute and inconclusive rates** of the noninferiority gate (the script
  reports pass rates only), and the **shadow stage** plan and time to decision per stage (write them
  in the report). Shadow traffic, real graders, delays and attrition are not simulated.
- `alpha/10` here means Bonferroni across ten looks, not a sequential design.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` run
directories you cite.
