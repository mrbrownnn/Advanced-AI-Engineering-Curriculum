# Lab Report — World Models Module 04, LAB A: Action Tokenizer Round-Trip and Contract Audit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: at which bin counts do percentile bounds beat min/max bounds on mean error? Say why it could reverse.
- Section 1: rank the end-point error of these cases: half the bins, wrong statistics, 3x rate, wrong frame.
- Section 2: which split gives the bounds, and which split is scored?
- Section 4: per-dimension mean error, max error, and clipping rate for both methods at four bin counts. Treat the gripper separately.
- Section 4: median and maximum end-point error per case. The episode is the unit, not the step.
- Section 5: does the method with the lower mean error also have the lower end-point error? Explain with the signed error of clipped values.
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, and the root cause in one sentence. Did the end-point error show it?
- Section 7: which contract field does each error shape point to: a gain, an offset, a wrong axis?
- Section 7: write the action contract of `arm_a` (order, units, frame, rate, gripper, statistics) and one load-time check per field.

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
