# Lab Report — Module 10, LAB C: Contradiction and Citation Audit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the error rate of newest-wins, majority, your rules, and the strict variant. At what record rate do the last two become equal?
- Work the Lesson 10.4 table by hand at 2026-03-15 and 2026-04-15, for both variants of rule 4. Then compare with the experiment's first four lines and explain every difference from the README.
- Assign a cost to a wrong value and to a needless abstention. From which cost ratio on do you prefer the strict variant?
- Compute correctness, completeness and coverage for Lesson 10.5 Answer 1 from one table before you run your code.
- Which evaluator would you trust, and for which metric? An evaluator can be wrong on many items and still land near the true aggregate: show it or refute it.
- Independent adjudication: label at least 30 claim-citation pairs from a real document set with a second person, blind to each other. Report kappa. The synthetic oracle does not replace this.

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
