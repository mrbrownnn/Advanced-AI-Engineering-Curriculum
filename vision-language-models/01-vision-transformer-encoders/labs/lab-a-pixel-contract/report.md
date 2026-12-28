# Lab Report — Vision-Language Module 01, LAB A: Reproduce and Break the Pixel Contract

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each of the eight faults, predict whether channel statistics move, and whether the pooled cosine falls on EVERY image. Name one kind of image where you expect no effect.
- Section 1: predict the mean and maximum difference, in levels, between the two resize backends. Will any pair be bit-identical?
- Section 2: the tolerance for matching the golden tensors, and why it is not zero.
- Section 4: one row per fault: stats alarm, range alarm, delta_max, rho, pooled cosine range.
- Section 5: the hypothesis puts EXIF and `tRNS` faults in one group. Do they behave alike? Explain with the pixels.
- Section 6: the planted bug: the measurement that exposed it, and the conclusion you would have written without it.
- Section 7: normalize a white pixel twice under SigLIP constants, by hand. What does that mean for scanned documents?
- Section 8: which results depend on the drawn images, and which are arithmetic?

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
