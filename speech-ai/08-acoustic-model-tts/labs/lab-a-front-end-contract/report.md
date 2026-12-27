# Lab Report — Module 08, LAB A: Front-End Contract Audit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the front-end share of heard-wrong sentences at 2% acoustic word error, for the rules normalizer and for the assisted one. Predict the acoustic error rate at which the share falls below one half.
- Section 2: which inputs of this experiment are assumptions? Name the ones that could decide the hypothesis alone.
- Section 4: the rate per category and stage for the baseline, and one raw -> normalized -> symbols -> L, 2L+1 row for each category.
- Section 4: unknown symbols, vanished symbols, and drifted words for each setting.
- Section 5: for which settings and acoustic rates did the hypothesis fail?
- Section 6: the three breaks. For each, name the check that caught it and one that did not.
- Section 7: a release gate for a phonemizer upgrade. Which check blocks, which one only warns?
- Section 8: what must you measure on your own traffic before you use the share as an argument?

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
