# Lab Report — Generative Media Module 04, LAB A: A Tiny DiT from Scratch

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the error of the lesson's FLOP formula against the profiler for DiT-XL/2 at 256 px, and for a 32-wide, one-block model with N = 16. State the convention.
- Section 1: at which token count does the formula come within 5%? Which ignored layer decides that?
- Section 2: which counts are exact, so that one mismatch refutes them, and which have a tolerance?
- Section 4: the token contents of one patch from a (row, column) latent; the maximum identity error; hand count and model count for DiT-XL/2.
- Section 4: formula error by token count, and the remainder for the DiT-XL shapes. Compare with the authors' 119, 525 and 29.1 Gflops.
- Section 5: did the 5% hypothesis hold? For which configurations?
- Section 6: for each break, which step-0 check saw it and what happened to the held-out loss.
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, and the root cause in one sentence.
- Section 7: name one check to add to a training pipeline so that the planted bug is found within ten steps.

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
