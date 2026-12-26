# Lab Report — Module 05, LAB B: Fusion and Triton Resource Trade-Off

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict launches, bytes, and ledger time for n = 65,536 at block 256, before and after fusion. Predict one cell where fusion loses, and name the cost term.
- Section 1: predict the NumPy winner among eager, preallocated, and fused blocks at n = 1,000 and n = 2,000,000.
- Section 4: keep three tables apart: counted work, ledger time on assumed device numbers, measured NumPy time.
- Section 5: the ledger and the NumPy timing may disagree. Which cost is missing from the ledger?
- Section 6: change one number in DEVICE or LIVE_VALUES until fusion loses warm. Is the value plausible? Say that the outcome follows from your assumption.
- Section 7: for one measured NumPy cell, subtract the terms you can explain. What is left, and what measurement would explain it?
- Section 7: write your rollback criterion: threshold, unit, number of pairs, and what happens on 'inconclusive'.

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
