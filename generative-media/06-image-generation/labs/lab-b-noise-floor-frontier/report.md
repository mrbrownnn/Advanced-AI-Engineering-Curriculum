# Lab Report — Generative Media Module 06, LAB B: Metric Noise Floor and Serving Frontier

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the real-vs-real FID at n = 1000 relative to n = 100. Predict which prompt slices, if any, separate the two models at n = 1000.
- Section 1: predict the gain at P50 and at P99 for no queue, for the same arrival rate, and for the same utilization.
- Section 4: every FID with its n, reference set, resize, and feature extractor.
- Section 4: component times and the share of the VAE for the full and the distilled model.
- Section 5: in which scenarios is the P99 gain smaller than the P50 gain? Name the assumption that decides it.
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, the root cause in one sentence, and which input makes it invisible.
- Section 6: the resize mismatch, the missing synchronization, and the evaluation on distilled prompts only. What would each have made you decide?
- Section 7: which configurations stay on the frontier, and which request types you would route to the full model.
- Section 7: a 20-pair blinded comparison: how many wins you need, and what 13 of 20 would let you say.
- Section 8: what a 16-dimensional toy encoder cannot tell you about Inception features with 2048 dimensions.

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
