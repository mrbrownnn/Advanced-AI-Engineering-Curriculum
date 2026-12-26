# Lab Report — Module 08, LAB D: Synthetic Mixtures and Active Labeling

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: signs and rough sizes for the 60% mixture at 40 and 400 unique real records, and the ranking of the three query policies on each workload at 200 minutes.
- State the mixture unit. For the 30% mixture by tokens, what is the share by examples?
- Mixtures: mean and rare-slice change with intervals, per workload, judge and round. Which differences are clearly not zero?
- Competing explanations for a rare-slice loss: fewer real rare tokens at equal budget, wrong synthetic labels, or lost modes. Which columns separate them? Which extra run would you need?
- Acquisition: compare at equal minutes and at equal money. Does any interval exclude zero? What is the smallest gain that would change your decision, and could 20 seeds have shown it?
- Label system: from `rater_disagreement`, how do you tell a weak rater from an ambiguous guide?
- Ancestry: remove the round 1 records and run `ancestry_errors` on round 2. What would a rollback of the generator have to remove?
- BREAK: your three attacks and what each one changed in your conclusion.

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
