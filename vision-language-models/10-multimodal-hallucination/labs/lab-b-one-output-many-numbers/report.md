# Lab Report — Vision-Language Module 10, LAB B: One Output Set, Many POPE Numbers

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the spread of recall and of F1 across the six scorers, once with the one-word suffix and once without it.
- Section 1: which scorer will give the highest recall on free-form answers, and which the lowest?
- Section 2: what is fixed in this experiment, and how do you know that it is fixed?
- Section 4: the scorer table for each split and prompt, with the unread count in every row.
- Section 4: the spread next to both standard errors. Why can the clustered one be smaller than the simple one?
- Section 5: test the three parts of the hypothesis one by one. Do they hold with the one-word suffix?
- Section 6: which parser reads "There is a dog in the image." as a miss, and which answers does the official parser never see?
- Section 7: a dashboard showed a yes-ratio of 0.50 for months. Which test would have shown that it cannot fire?
- Section 8: write the scoring contract that you would put next to a POPE number.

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
