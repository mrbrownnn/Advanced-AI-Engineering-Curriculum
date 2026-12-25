# Lab Report — Module 07, LAB D: Release Regression and Conformal Scope

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the realized coverage of the frozen filter on the four test sets and for each language, and name the slice you expect to regress.
- Conformal Filter Record: calibration ids and lineage, decomposer / scorer / label-guide versions, `n`, `alpha`, `k`, `q_hat`, retained fraction, abstention rate, coverage with interval overall and by slice, required-test output (i)-(iv).
- Scope statement in two sentences: what is guaranteed, averaged over what, under which assumption. Then list four things it does not promise.
- For each test set: is exchangeability plausible? Decide before you read the coverage. Did abstention or retained fraction reveal the violation?
- Filter against gate: same guarantee, different cost. Compare retained fraction and abstention rate, and say who would prefer each.
- Judge v2 as the calibration label: what is covered, and by how much does true coverage fall short?
- Planted bug: the measurement that exposed it, the symptom, and the root cause in one sentence. Why did every coverage check stay green?
- Release manifest: every versioned component of both releases, and which of them changed.
- Fill the 2x2 (release by judge) overall and for the worst slice. Which part of the dashboard change belongs to the judge?
- The new release has the lower ECE. Is it better calibrated for every slice?
- Incident decision: ship, block or route around a slice? Give rollback and recalibration criteria that name a statistic, a slice, a margin and a sample size.
- Five intervals are read per release. What does that do to your error rate, and what would you predeclare?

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
