# LAB B — Grader Meta-Evaluation

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 15.3).

## The situation

You want an automatic grader in a release gate. Before that, you must know what each
grader gets wrong. You have 400 pairs of answers to unit-conversion questions in four
slices (plain, verbose, cue, ambiguous), an exact matcher and a rule checker that you
write, two judges, and three raters.

**The judges and raters are simulations** (`fixtures/worldb.py`). They reproduce the
mechanisms: order, length and identity-cue sensitivity, noise, abstention, leniency,
rater error. Their numbers say nothing about real models or people. Your grader code
must not read `correct_a` or `correct_b`.

## PREDICT gate

Fill `report.md` §1-2 and commit them before running `experiments/`.

## What to build (`starter/meta_eval.py`)

Exact and rule-based graders; position-to-identity mapping; tie-adjusted rate, swap
consistency and order balancing; confusion, kappa, Wilson intervals and a per-slice
report; blinded packets and adjudication; a correction of a judge's pass rate from a
small labeled sample; a per-slice policy (automatic, dual grade, expert).

The docstrings are the contract. The correction is one step beyond §06: it shows what
independent labels buy you besides a veto.

## Scope

Covered here: the five grader paths, order swap, length and identity cues, ambiguous
cases, two judge configurations, repeat stability, abstention retries, cost and latency
(simulated).

You still do on real systems: write and vary the rubric and judge prompt, fix the judge
model and parser versions, recruit and qualify raters, and measure real latency and
cost. The rubric is not varied in this package.

## BREAK

- Forget to map the swapped verdicts back to identities. Which numbers still look fine?
- Draw the calibration labels from the `plain` slice only and correct the whole
  population. What happens to the estimate?
- Find a slice where a grader decides nothing. What should the gate do there?

## Run

```bash
cd 15-evaluation-engineering/labs/lab-b-grader-meta-evaluation
python -m pytest tests -q                 # your starter/
python experiments/run_meta_eval.py       # results/<stamp>-meta-eval/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` with your grader card, your `starter/`, and the cited `results/` runs.
