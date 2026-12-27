# Lab Report — Generative Media Module 04, LAB B: Resolution and Sampling Cost Profile

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the 512 to 1024 px growth in forward FLOPs for DiT-XL/2, and the token count where attention passes one third of block FLOPs.
- Section 1: predict whether the decode share of image time rises or falls with resolution at a fixed step count. Give the reason.
- Section 2: which numbers are exact arithmetic, which are measured on your CPU, and which are simulated?
- Section 4: slopes of time against N for FLOPs, fused and unfused; time of the sampling loops relative to S = 10, g = 1. Add the machine load.
- Section 4: the decode share by N and by S x g.
- Section 5: judge each clause of the hypothesis on its own: S x g, super-linear growth, and the visible decode share.
- Section 6: your predicted and the simulated batch limit at 1024 px, and the allocation that sets it.
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, the root cause, and the wrong decision it would have caused.
- Section 7: diagnose Incident GM4.1: how much of the 6x does the FLOP model explain, and which measurement separates the remaining explanations?
- Section 8: what would you have to measure on a GPU before you use any of this in a capacity plan?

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
