# Lab Report — Module 26, LAB A: Memory Ledger and Recompute Boundary

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the longest sequence that fits in 80 GB for `zero3` with one layer per group, for the policies none, selective, and full. Name the first term that breaks each plan.
- Section 1: predict the share of saved bytes that selective recomputation removes in the tiny layer at s = 32 and s = 1024.
- Section 2: state your falsifier for the ledger as a number, against state bytes alone and against state bytes plus a fitted constant. Why is the second rival fairer?
- Section 4: the table of errors for each predictor at 80 GB and at 16 GB.
- Section 4: the residual (trace minus ledger) for `zero2` and `zero3`, attributed to a tag in the snapshot.
- Section 5: measured bytes against the formula. Which part of the formula transfers to this layer, and which constant does not?
- Section 6: the planted bug: the setting that exposes it, the measured gradient error, the cause in one sentence, and why the loss did not show it.
- Section 7: add one term to the ledger that removes the residual. When does your new term predict too much?
- Section 7: choose a policy for s = 2K, 8K, and 32K. Give bytes, replayed FLOPs, and one case that would reverse the choice.
- Section 8: which results are true by construction, because trace and ledger share formulas?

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
