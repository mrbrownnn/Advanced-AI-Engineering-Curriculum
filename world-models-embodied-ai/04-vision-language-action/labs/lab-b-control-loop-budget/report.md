# Lab Report — World Models Module 04, LAB B: Control-Loop Latency Budget

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: choose a control rate. By hand, compute t_call and f_max for one-step tokens, an 8-action token chunk, and a 10-step head.
- Section 1: is there a rate that no token chunk can reach, however long? Compute it before you run anything.
- Section 1: predict which scheme follows the fast object best, and whether that scheme meets its deadline.
- Section 2: say which numbers are simulated and which are measured, and on what.
- Section 4: p50, p95, and max of t_call, late chunks per minute, idle share, and mean and maximum age for each scheme at your rate.
- Section 4: the stage table of the stand-in. Which stage grows with a second camera, and which grows with the chunk?
- Section 5: compare the age of head and token chunks under the same schedule. What makes the head's actions fresher: the head, or when the call starts?
- Section 6: the effect of a second camera, another job, and a slow first call. Which ones does the median hide?
- Section 7: choose a scheme, a chunk size, and a lead for your rate. State the late-chunk rate you accept and what the controller does when a chunk is late.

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
