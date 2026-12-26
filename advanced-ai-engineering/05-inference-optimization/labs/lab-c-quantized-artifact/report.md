# Lab Report — Module 05, LAB C: Quantized Artifact: Memory, Quality, and Kernel Reality

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for INT8 g=128 and INT4 g=128, 32, 8, 24, predict effective bits, resident reduction, and peak reduction for one call. Predict which ones use more peak memory than float32.
- Section 1: predict the sign of the accuracy change for W8A8 with and without smoothing, in both domains.
- Section 4: attach the complete manifest of two artifacts. Mark a field unknown rather than leaving it blank.
- Section 4: reconcile one file: file bytes = payload + padding + metadata + header and alignment.
- Section 4: copy the operator list of one supported and one unsupported group size.
- Section 5: compare accuracy change and logit RMSE on the shifted domain. Do they agree on which arm is worst? Which one would you gate a release on?
- Section 6: pick a new calibration set (more shifted, or with fewer samples) and rerun. What changed?
- Section 8: list what is still unmeasured before you could call this artifact a serving improvement.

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
