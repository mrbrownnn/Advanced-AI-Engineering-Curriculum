# Lab Report — Module 39, LAB A: Feedback Ledger and Nonresponse Correction

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the naive up share and its error against truth, the IPW bias at `gamma` = 0, 0.4 and 0.8, and how many of 100 intervals will contain the truth at `gamma` = 0.
- Before running: at `gamma` = 0.8 with `prompt_answer` = 1.0, will IPW be biased? Say why.
- Declared practical margin (the lab uses 0.03): state yours, and how often each cell misses it.
- Arm size: compare the 20% and 5% arms. What arm would your margin need?
- Ledger: fraction of thumbs missing at 0, 3, 12 and 24 hours after the window closes. Choose a maturity rule.
- Regenerate: the gap per stratum. What would you need on a real product before calling regenerate a defect signal (CLM-050)?
- Lesson 39.2 guided practice (b): design the arm you would run, and the test of CLM-056.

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
