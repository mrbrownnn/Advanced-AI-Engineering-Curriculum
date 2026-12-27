# Lab Report — Speech Module 09, LAB C: Vocoder Families under Matched and Mismatched Contracts

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: rank the five mismatches (floor, f_max, scale, norm, power) by the damage you expect, for each proxy.
- Section 1: predict the sign of "Fourier minus time-domain" log-f0 RMSE on singing, and why.
- Section 2: name the experimental unit. Why does the bootstrap resample speakers and not clips?
- Section 4: the paired table, mismatched minus matched, with intervals. Mark every cell where a mismatch looks harmless or better.
- Section 4: the "tracker error only" rows. What is the smallest f0 error you can claim?
- Section 5: how many clips does log-f0 RMSE cover in each condition? What does it hide under the norm mismatch?
- Section 5: mel L1 and the spectral distance disagree about the floor mismatch. Which is right, and for whom?
- Section 7: the loss budget at mel weight 45 and 15 for your own values. Where is the weight 2 applied, by file and function?
- Section 8: which of your conclusions would you repeat about a released checkpoint without measuring it? Give the reason for each one.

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
