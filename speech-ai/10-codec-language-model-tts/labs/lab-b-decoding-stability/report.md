# Lab Report — Speech Module 10, LAB B: Decoding Stability, RAS, Length Guards and Serving-Path Parity

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict, for `copy` = 0 and `copy` = 0.3, the `max_len` hit rate and the excess 2-gram rate of the engine path without RAS against the port. Predict whether the paper's rule and the port trigger on the same steps when a prompt is present.
- Section 2: the engine path differs from the reference in two ways, RAS and truncation (top-k against top-p). Which extra path separates the two effects?
- Section 4: trigger probability, repeat-after-trigger probability and share of differing steps, for both thresholds and both phases.
- Section 4: for each path and sentence class, `max_len` hits, duration ratio, WER, and excess 2-grams.
- Section 5: which part of the pre-registered hypothesis failed? Which metric could not see the failure, and why?
- Section 6: the planted bug: the measurement that exposed it, the first differing steps, the root cause in one sentence, and which of trigger rate, duration and WER would have raised an alarm.
- Section 6: the `numbers` class: which guard fails, and what should the guard count instead of text tokens?
- Section 7: write the smallest dashboard (three metrics, with slices) that would have caught RAS being switched off silently. Test it on your rows for normal sentences only.
- Section 8: `copy` is an assumption. What would you measure on a real checkpoint to know whether it is near 0 or near 0.3?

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
