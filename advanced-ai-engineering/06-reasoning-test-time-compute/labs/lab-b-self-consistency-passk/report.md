# Lab Report — Module 06, LAB B: Self-Consistency, pass@k, and Correlated Error

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Derive the four models of Lesson 6.2. For each, name the independence assumption and one case where it fails.
- Before running: for each stratum, the direction of oracle success and selected accuracy from k=1 to k=15, your `lam`, and your tie rule.
- Write down the sampling protocol that makes draws independent. Which line of `sample` breaks it in each other protocol?
- Report population pass@k per item and averaged next to the pooled IID value. Explain the difference with the correctness correlation.
- Which strata lose selected accuracy while oracle success rises? Which diagnostic predicts this: correctness correlation or agreement among wrong answers?
- Normalizer: one split error and one merge error you found, and the change in accuracy each one caused.
- At which width, if any, does voting pay for itself against one direct answer? Give the interval, and repeat with the other tie rule.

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
