# Lab Report — Module 08, LAB C: Leakage and Decontamination Red Team

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: a table of matcher by relation type with your predicted recall, and your predicted order of the four splits.
- Contamination ledger: matcher, threshold, documents removed by kind, false merges by kind, and benchmark score after removal compared with the score after removing exactly the derived documents.
- Residual risk: turn `residual_upper95` into a maximum number of leaked documents still in the corpus. Write the claim you are allowed to make, starting with "no match under".
- Tail loss: which matcher deletes the minority notices, and why are they not duplicates? Propose a rule that keeps them.
- Clusters: two documents can share a cluster and still have a low score with each other. Find a pair, or explain why there is none here.
- Splits: which split matches deployment for new entities, and which for returning ones? What gap is left, and which mechanism causes it?
- BREAK: the input you gave `starter/bugged_holdout.py`, the accuracy you expected and got, how it changed with the number of columns, and the root cause in one sentence.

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
