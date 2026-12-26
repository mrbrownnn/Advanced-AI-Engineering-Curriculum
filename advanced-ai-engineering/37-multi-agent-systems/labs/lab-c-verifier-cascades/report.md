# Lab Report — Module 37, LAB C: Error Cascades and Verifier Correlation

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: with `p_eff`, predict success at k=10, p=0.85 for each verifier. Predict which catches more: the same-context verifier or the deterministic check.
- Section 2: state both amplification definitions and the single-agent baseline you compare with.
- Section 4: predicted against measured success per arm, catch rate on natural and planted errors, and the implied correlation.
- Section 4: task-level and trace-level amplification side by side. Which would you quote, and with what words around it?
- Section 4: MAST counts for one arm and coder agreement.
- Section 5: find a cell where success is ABOVE the independence prediction. Why, and what does that do to the hypothesis?
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, root cause in one sentence, and which assumption of `p_eff^k` it breaks.
- Section 8: what would you have to measure on a real system to use these formulas?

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
