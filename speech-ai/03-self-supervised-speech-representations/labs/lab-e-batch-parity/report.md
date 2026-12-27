# Lab Report — Speech Module 03, LAB E: Batch and Normalization Parity

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the largest feature difference between single and batched inference at padding ratios 0, 0.5, 0.67 and 0.9, for a group-norm and for a layer-norm encoder.
- Section 1: predict which of the two encoders gets better when it receives an `attention_mask`, and why.
- Section 2: state your tolerance for "equal" and where it comes from. Float error is not zero.
- Section 4: feature difference, changed transcripts and token error rate by checkpoint, ratio and mask setting.
- Section 5: does the error rate follow the feature difference? Find a case where one changes and the other does not.
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and why its size does not grow with the padding ratio.
- Section 7: choose a serving policy for each checkpoint (mask, bucket limit, or no batching) and show the re-measured parity.
- Section 8: connect your result to Incident 03.1. Which symptoms does this lab explain, and which need labs A, B or D?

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
