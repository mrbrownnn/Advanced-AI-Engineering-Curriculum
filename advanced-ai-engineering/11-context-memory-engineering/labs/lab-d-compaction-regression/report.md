# Lab Report — Module 11, LAB D: Compaction and Memory Regression

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: for each method, name the slice it will lose first as the ratio falls from 0.50 to 0.10.
- Before running: is there a method that loses no slice at 0.50? If you find one, the hypothesis of §06 fails at that point; say so.
- Before running: at which hardware and load will fewer tokens be slower?
- Results: success by slice and ratio, retention of the forgotten value, and what recovery from raw events costs in tokens.
- Stage counts N0 to N5 with denominators, chain rate, end-to-end rate and bypass, for every oracle. Which single fix buys most?
- How do the memory-disabled replay and the bypass count explain the gap between the two rates?
- Latency: the three terms for one faster and one slower point. Which term changes with load?
- Which losses follow directly from the rules in `world.py`? Which finding would you expect to survive with a real model?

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
