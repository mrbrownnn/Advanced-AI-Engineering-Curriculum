# Lab Report — Module 26, LAB B: Parallelism and Overlap Trace Laboratory

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each world in `run_configs.py`, predict whether the plan with the least summed communication is also the fastest. Include the calm control world.
- Section 1: before running `run_trace.py`, use the quiet trace to predict the step time of 8, 4, 2, and 1 buckets.
- Section 2: what result would falsify the hypothesis? What would the control world have to show for the named troubles to be the cause?
- Section 4: a table with every process group of one plan you defend: axis, ranks of one group, node crossing, and the collective in forward and in backward.
- Section 4: the bubble from the formula and from your simulator, balanced and with one stage 25% slower, for m = 16 and m = 64.
- Section 4: the bucket table for the fixture. Which bucket gates the optimizer?
- Section 5: where did the quiet-trace prediction miss, and in which direction? Name the assumption.
- Section 6: the planted bug: the smallest trace that shows it, the reported and the right value, and the cause in one sentence.
- Section 7: exposed communication in the middle of the step and exposed communication at the end. Which one can you remove by rebucketing? Which one is caused by something else?
- Section 7: the plan you would run, its closest rival, and the measurement that would reverse your choice.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

## 3 ENVIRONMENT

```yaml
hardware: CPU | COLAB(<gpu>) | TRACE
os: _
python: _
packages: _          # pinned versions
commit: _            # git rev-parse HEAD
dirty_tree: _        # git status --porcelain empty?
seeds: _
```

## 4 RESULTS

Raw data path(s), checksums, and the aggregation command. Tables with
uncertainty at the correct unit. State quantile convention and failure
semantics.

## 5 PREDICTION vs OBSERVATION

| Prediction | Observed | Gap | Explanation of gap |
|---|---|---|---|

Was the falsifier triggered? What did you learn that you did not expect?

## 6 BREAK

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?
