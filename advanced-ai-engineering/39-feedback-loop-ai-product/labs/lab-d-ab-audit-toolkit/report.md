# Lab Report — Module 39, LAB D: A/B Test Audit Toolkit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the chance that a healthy test raises at least one SRM alarm in 14 daily looks at alpha 0.05.
- Before running: predict the CUPED variance ratio at rho 0.6, coverage 1 and 0.7, and the realized power of the test whose covariate turns out constant.
- Before running: will a user-randomized test see the shared-cache effect?
- SRM: which loss rates are caught? What did the biased effect say when you read it anyway?
- Compare your SRM degrees of freedom with the pinned GrowthBook behavior (Lesson 39.5, Section 09). When do they differ?
- Release: show the approval A/B passing and the correctness guardrail failing.
- Cache: give both estimates with intervals. Which question does each answer?
- Streaming: what would you have to measure on real users to test CLM-053? Why does this lab not test it?
- Incident 39.1: which of your tools tests which competing hypothesis?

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
