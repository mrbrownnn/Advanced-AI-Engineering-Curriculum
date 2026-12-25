# LAB B — Paired Migration Report

**Hardware**: CPU
**Effort**: 3h (2h implementation, 1h analysis)

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 17.2, Module 15 Lesson 15.4).

## The situation

A new model version looks as good on average. Before you switch, you must say
RELEASE, HOLD or INCONCLUSIVE, with a contract you wrote before seeing results.

## What to build (`starter/`)

| File | You write |
|---|---|
| `blocks.py` | join old/new pairs, one effect per independent block, intervals |
| `release.py` | flip table, gate states, decision, planning size |

`starter/data.py` is provided. It generates synthetic paired logs with effects you
choose. `fixtures/lesson172.json` holds the worked counts from Lesson 17.2.

## PREDICT gate

Fill `report.md` §1-2, including block definition, margins and the one look, and
commit **before** running `experiments/`.

## Run

```bash
cd 17-harness-evolution/labs/lab-b-paired-migration-report
python -m pytest tests -q
python experiments/run_migration.py
```

## BREAK

1. Swap in the unpaired interval and the row-independent interval. Show what each one
   loses or wrongly gains.
2. `starter/bugged_blocks.py` is a user-level summary a teammate wrote. It runs and its
   numbers look reasonable. It is wrong. Find out how by measuring what it reports on
   logs you control, then fix that file. `tests/test_break.py` stays red until you do.

## What this covers of §06

- Covered: model version and slice effects, repeats per item, block definition, flip
  tables, block effects, intervals, $\Delta$acc, $r_{reg}$, gate states, planning size.
- Simulated only: **format variants**. A variant is a number added to the new arm's
  pass probability, so the spread is an input, not a finding. Measuring real spread
  needs a real model.
- You write yourself: the flip examples. List the failing items behind each `b`.
- If no gate refutes, report that, and say whether you had the planned number of
  blocks. It is not proof of no regression.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` run
directories you cite.
