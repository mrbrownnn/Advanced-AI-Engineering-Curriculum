# Lab Report — Speech Module 02, LAB E: Frame Rate and Augmentation Budget

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict encoder positions for 30 s at hops of 5, 10 and 20 ms with stem strides 2, 4 and 8. Which cells cost the same?
- Section 1: predict the attention time of 3,000 positions relative to 1,500, and say what could push the measured ratio away from it.
- Section 1: predict in which scene a zero fill is worse than a mean fill. Use the scaling (x + 4) / 4 in your reason.
- Section 2: the repeat count, the warm-up rule, and the thread count of your timing.
- Section 4: the table of positions and measured attention time, with measured and predicted ratio side by side.
- Section 4: for LB and SM, the longest and the mean masked time in seconds and the masked share of channels, copied and re-derived.
- Section 5: is the zero fill always the worse one? Explain the scene that disagrees.
- Section 7: the policy you would ship for a 20 ms, 128-bin frontend, and the assertion that stops the next person from copying the old one.
- Section 8: why these error rates say nothing about training with masks.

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
