# Lab Report — Generative Media Module 05, LAB B: One Round of Reflow

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict S before and after one round, and sliced W2 at 1, 2 and 32 NFE for both models.
- Section 1: predict which one-time cost is larger here, pair generation or training. Use `forward_equivalents`.
- Section 2: what is the experimental unit? What do the base and the reflow model of one seed share?
- Section 4: S and the quality curve per training seed, with the floor. Report NFE 32 even if nothing changed.
- Section 5: if reflow did not do what you predicted, is the method wrong or the pipeline? Name the measurement that decides.
- Section 6: the planted bug: the step at which the measurement changed, the root cause in one sentence, and which checks it passed.
- Section 6: with pairs from 2 solver steps, compare S, quality at 32 NFE, and the two endpoint gaps. What did the model learn?
- Section 7: the cheapest acceptable NFE for each model, the break-even volume, and what changes if you compare against a fixed 32 NFE instead.
- Section 8: which of these costs would dominate for a real image model, and what can you not conclude from a 2-D toy?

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
