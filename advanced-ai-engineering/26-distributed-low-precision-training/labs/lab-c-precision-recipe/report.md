# Lab Report — Module 26, LAB C: Low-Precision Recipe Breaker

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each recipe in `recipes.py`, predict whether it passes at step 800 and at step 1600, with and without drift.
- Section 1: predict which signal comes first in a failing run: the zeroed share or the loss gap.
- Section 2: your rejection boundary, as numbers, and why a smaller gap would not change a decision.
- Section 2: a recipe manifest for each arm: format per tensor, scale timing, values per scale, rounding, accumulator, master weights, high-precision islands.
- Section 4: saturated share, zeroed share, and error per tensor kind and policy, next to the scale bits per value.
- Section 5: which part of the hypothesis was wrong or too broad? Treat "finer lowers clipping", "costs metadata", and "short runs are not enough" separately.
- Section 6: for each break, the number that exposed it and the mechanism in one sentence.
- Section 7: does the Hadamard rotation help in every case? Give one case for it and one against it.
- Section 7: name a failure that your zeroed-share signal does not see. What would you log instead?
- Section 8: what would you need before you could say anything about a real FP8 run?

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
