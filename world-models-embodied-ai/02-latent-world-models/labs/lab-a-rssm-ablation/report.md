# Lab Report — World Models Module 02, LAB A: Build and Ablate a Small RSSM

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: a table of 3 variants (full, no deterministic path, no stochastic path) by 3 test cases (position at H = 50, object after a drop, cue 30 steps later). Mark each cell "works" or "breaks".
- Section 1: predict which of the four free-bits and beta_rep settings collapses, and how you will see it.
- Section 2: which metric decides the object test case, and why did you choose it before running?
- Section 4: position error by horizon, energy score, recall accuracy, KL per step, probe R^2 and training time, with the spread over seeds.
- Section 5: for each of the three parts of the hypothesis, say whether it held, and under which metric.
- Section 5: is a low KL evidence of a good prior or of a collapsed posterior? Use your probe numbers for h and z.
- Section 6: the planted bug: the measurement that exposed it, its root cause in one sentence, which variant it does not affect, and why.
- Section 7: use the bound of Lesson WM2.1 to argue for one imagination horizon. Does your measured curve grow like the bound?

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
