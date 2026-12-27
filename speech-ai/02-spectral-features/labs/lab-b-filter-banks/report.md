# Lab Report — Speech Module 02, LAB B: Rebuild Three Filter Banks

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the number of empty filters for 256 Slaney bins at n_fft 400, before you run it. Show the width you compared with the 40 Hz bin spacing.
- Section 1: predict the minimum peak weight for 128 HTK bins at n_fft 400. Is any filter empty?
- Section 2: name your source for each constant (scale, norm, corner, log step) and mark it as a formula from the lesson or as read in library code.
- Section 4: the resolution table for 23, 80, 128 and 256 bins at n_fft 400 and 512.
- Section 4: the swap table. Which swap is only a fixed offset per channel after the log, and why?
- Section 5: the library comparison: library, version, maximum difference per case. If a library was not installed, write "not compared", not "matches".
- Section 6: 256 bins at n_fft 400, and Slaney swapped with HTK. Would a shape check catch either of them?
- Section 7: a team wants 128 HTK bins on a 400-point FFT. What do you tell them, and what would you change first?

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
