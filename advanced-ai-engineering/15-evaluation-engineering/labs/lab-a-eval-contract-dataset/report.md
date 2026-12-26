# Lab Report — Module 15, LAB A: Evaluation Contract and Dataset

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Lab prompts:
- Over 100 seeds, how often will naive row scoring and your contract disagree on the sign of B minus A?
- Which will be wider, the naive interval or yours, and by what factor?
- What would the same two numbers look like in the control scenario?

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

Lab prompts: write your contract (decision, population, unit, boundary, estimand,
thresholds, missingness). For each injected fault, predict the shift of the naive and the
controlled estimate.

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

Lab tables: coverage map (rows and users per cell, before and after the manifest);
leakage and exclusion counts by reason; weighted and unweighted effects with the checks
sum(weights)=1 and item counts = items; the overlapping-slice sum; the critical-slice gate.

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

Limitations register: list every way an item could still be biased that your
manifest cannot see (paraphrases, tuning feedback, wrong target shares, ...).
