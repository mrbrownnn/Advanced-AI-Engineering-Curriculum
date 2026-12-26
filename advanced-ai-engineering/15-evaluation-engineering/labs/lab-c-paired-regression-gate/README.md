# LAB C — Paired Regression Gate

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 15.4).

## The situation

System B is better than A on average. You must decide RELEASE, HOLD or INCONCLUSIVE
from paired results in which users contribute several rows, some tasks are critical,
and there are many tempting ways to make the answer come out as RELEASE.

All data is **synthetic**: fixtures R-15 and P-15 from the lesson, and generators in
`fixtures/simc.py`.

## PREDICT gate

Fill `report.md` §1-2 and commit them before running `experiments/`.

## What to build (`starter/release_gate.py`)

Paired and block effects, block t interval, block bootstrap, the three gate states,
critical-slice gates, the decision, planned looks and multiplicity, rerun arithmetic,
planning with a simulation check, and `run_gate`, which emits the Release Decision
Record. The docstrings are the contract.

## Scope

Covered: the seven contract items of Lesson 15.4, R-15, P-15, repeats, seeded coverage
and planning simulations, and the six gate abuses of §06.

Yours to do: the written Release Decision Record for one scenario of your own, with a
contract committed before the data is generated, the look log, and the named owner of
any risk acceptance. Real system revisions are not run here.

## BREAK

1. Predict, then watch in the experiment: tiny slices, metric shopping, rerun until
   pass, aggregate compensation, deleting failures. Then try each on your own code.
2. Planted bug: `starter/bugged_slice_report.py` is a teammate's per-slice report. It
   runs, matches the fixtures, and is wrong on some data. Find out on which data by
   measuring its behaviour (compare sample sizes, simulate a gate at its margin), then
   fix it in place. `tests/test_break.py` turns green when it is fixed.

## Run

```bash
cd 15-evaluation-engineering/labs/lab-c-paired-regression-gate
python -m pytest tests -q                 # your starter/
python experiments/run_gate_study.py      # results/<stamp>-gate-study/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` with the Release Decision Record, your `starter/`, and the cited runs.
