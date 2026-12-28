# Lab Report — Vision-Language Module 01, LAB C: Patch Grids and Position Interpolation

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the pooled cosine to the native run at 57, 60, 72 and 112 px. The encoder was trained at 56 px with P = 8. In which of the four does the position table change at all?
- Section 1: predict the cosine between two kernels at the same size. Which gap is larger: between kernels, or between any kernel and native?
- Section 2: larger inputs change three things at once. Name them. Which control in `run_resolution.py` separates what?
- Section 4: pooled cosine and top-1 against size, one line per arm. Mark the sizes that do not divide by 8.
- Section 5: is the fall monotone in the stretch? Explain the 60 px column without using the word "interpolation".
- Section 6: for each wrong table (transposed, CLS not separated, no positions) say whether shape accuracy shows it, and whether anything raises.
- Section 7: decide for a 56 px encoder that gets 112 px images: refuse, interpolate (name the kernel), resize the image, or retrain. Give the evidence.
- Section 8: which part of the result is specific to a 7 x 7 trained grid?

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
