# Lab Report — Module 37, LAB D: Trajectory Attribution Under Seeded Ground Truth

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict step and agent accuracy for each method at the base setting, and the persistence at which replay stops being the most accurate.
- Section 4: a table per method with both accuracies, Wilson intervals, mean calls, and fix success. A call that reads the whole log is not the same price as one that reads a step; say how you would price them.
- Section 5: can agent accuracy ever be below step accuracy here? Which part of the hypothesis could the data have refuted, and which could not?
- Section 6: how often each method blamed the later symptom, and the effect of persistence and flake on replay.
- Section 7: replay names a step where a rerun succeeds. Give a case where that step is not the cause.
- Section 7: the incident judge blames the writer in 70% of failures. Design the validation run that would let you act on it, with a threshold.
- Section 8: what nondeterminism would your own system have, and could you pin it?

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
