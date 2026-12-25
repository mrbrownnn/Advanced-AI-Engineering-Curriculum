# Lab Report — Module 17, LAB C: Optimizer Under Holdout Governance

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Declare here: train, validation and confirmation populations and sizes, candidate budget, maximum looks per confirmation sample.

- Predict the mean validation-confirmation gap for K=30, m=400 with equal independent candidates.
- Will stronger correlation between candidates, unequal quality, or adaptive proposals move it up or down? Why?
- How often will the carried-over prompt beat the selected one on confirmation?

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

## Lab-specific questions (answer after running)

1. Where did the toy prediction match, and where did it miss? Name the assumption that broke.
2. List every component of the gap that could be present in each cell. Which can you separate?
3. What did the gamed metric report on validation, and what did confirmation report?
4. How much optimism did reusing the confirmation sample add?
5. Source trace at `stanfordnlp/dspy` commit `9c900c7de0a3cc3114c23fe8202ebe48e2206ce1` (§09): trace `MIPROv2.compile` through `_set_and_validate_datasets`, `_optimize_prompt_parameters` and `_perform_full_evaluation`; then `BootstrapFewShot.compile` → `_bootstrap` → `_bootstrap_one_example`, and `Evaluate.__call__`. Record files, symbols, entry path, split behaviour, promotion rule, demonstration filtering, error scoring, and what you did not execute.
6. Reconcile a 30-candidate plan with the traced call pattern. What is not counted by `call_ledger`?
