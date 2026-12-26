# LAB C — Optimizer Under Holdout Governance

**Hardware**: CPU
**Effort**: 3h (2h experiment and code, 1h analysis), plus 2h source trace

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 17.3-17.4).

## The situation

An optimizer tries many prompts and reports the best validation score. That number is
too high. You must measure how much, avoid using up your confirmation data, and
decide whether the winner really beats the prompt you already have.

## What to build (`starter/`)

| File | You write |
|---|---|
| `toy.py` | the winner's-curse toy and its two sensitivity checks |
| `optimizer.py` | scoring, call accounting, a search loop that logs every candidate |
| `holdout.py` | confirmation data with a look budget and a paired comparison |

`starter/world.py` is provided. It is a **simulation**: candidates have a hidden true
quality, item difficulty is shared between candidates, and it has a gameable grader and
a shifted population. It is not DSPy and calls no model.

## PREDICT gate

Fill `report.md` §1-2 and commit **before** running `experiments/`.

## Run

```bash
cd 17-harness-evolution/labs/lab-c-optimizer-holdout
python -m pytest tests -q
python experiments/run_optimizer.py
```

## BREAK

Optimize the gameable metric (`metric="keyword"`), confirm with the valid grader, and
explain what you see. Then reuse one confirmation sample to choose between rounds and
measure what that costs.

## What this covers of §06

- Covered in simulation: the Lesson 17.4 toy, correlated (`shared`) and unequal candidates, $K$,
  $m$, adaptivity, valid versus gamed metric, same versus shifted confirmation, paired
  flips against carry-over, candidate history, call cost.
- You do yourself: running a real optimizer (DSPy or equivalent) on a real model, grader
  error rate on real outputs, and the **pinned source trace** (§09). The trace
  questions are in `report.md`.
- One gap is never attributed to a single cause. One noisy reversal is not proof.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` run
directories you cite.
