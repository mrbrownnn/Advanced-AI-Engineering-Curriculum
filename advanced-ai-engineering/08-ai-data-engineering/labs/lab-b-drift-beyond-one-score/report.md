# Lab Report — Module 08, LAB B: Drift Without a Single-Score Story

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the AUC for harm of PSI on x at n = 3000, and the rule with the lowest held-out cost at each miss cost.
- Shift-family matrix: for each of the eight families, the factor that changed, the factor held invariant, the PSI, the overall and rare-slice error change, and whether an unlabeled monitor could tell.
- Metric definition: write your alert as one full sentence, with population, window, n, bin edges, zero policy and threshold.
- The threshold accuracy in `run_shift_grid.py` is picked on the same rows it is scored on. In whose favour is that? Does it change your conclusion?
- The AUC depends on which families are in the grid. Remove two families and recompute from `raw.jsonl`. What does an AUC below 0.5 mean here?
- Alert rules: cost, recall, false alerts and delay on held-out windows, with the interval. Does the ranking change with the miss cost? Labels are free in this simulation; at which label cost would your choice change?
- BREAK: the two counterexamples, the identical-P(X) pair, and the no-shift setting that crosses your own threshold.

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
