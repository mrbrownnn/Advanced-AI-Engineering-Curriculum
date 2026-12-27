# Lab Report — Speech Module 06, LAB E: Word Timestamps at Tight Tolerance

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the share of word starts within 20, 50, 100 and 200 ms for both methods. Predict the sign of the error after a pause: does the word start too early or too late?
- Section 1: which kind of word will be worst: first in the window, after a pause, last, or none of them?
- Section 2: which errors are paired between methods, and which unit do you resample for an interval?
- Section 4: the tolerance curve with counts. The same data sliced by "after a pause" and by position in the window.
- Section 4: the effect of `medfilt_width` at 50 ms and at 200 ms.
- Section 5: explain the error after a pause from the DTW rules alone. Which row must own the positions where nobody speaks?
- Section 6: the tuned checkpoint with the base head list: does the output look broken to a user? What check would have caught it?
- Section 7: the head list you found by calibration, and the curve after the change, on clips that were not used to choose it.
- Section 8: the product redacts names. Which tolerance does it need, on which side, and which words fail it?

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
