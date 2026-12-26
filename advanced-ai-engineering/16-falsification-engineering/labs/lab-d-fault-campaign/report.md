# Lab Report — Module 16, LAB D: Stochastic Search and Fault Campaign

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- §1: predict yield per cost for both policies at budgets 60, 200 and 800, and state the difference that would make you switch policy.
- §2: trial unit for the race, for the campaign and for the workload sample. Which are IID, and why?
- §4: rates as k/n with exact intervals. Distinct-value checks on the replay harness before and after your fix.
- §4: fault matrix (fault x invariant), union and overlap of clusters between policies, yield with its bootstrap interval.
- §6: the replay bug (instrument, symptom, root cause in one sentence), the adaptive-trial misuse, the cleanup failure.
- §7: was the hypothesis refuted? Name a competing explanation (cost model, pool size, severity weights) and the run that would separate it, as a new pre-registered campaign.
- Ledger: one entry per promoted cluster with every field of Lesson 16.6 Worked Example A, plus a TODO_VERIFY list.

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
