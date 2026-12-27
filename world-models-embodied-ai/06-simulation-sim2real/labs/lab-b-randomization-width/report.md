# Lab Report — World Models Module 06, LAB B: Randomization Width Against a Held-Out Pseudo-Real Simulator

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: rank the regimes by pseudo-real success before you run. Say what latency adds and what width adds.
- Section 2: table of parameter, range, and justification (measured, tolerance, or guess).
- Section 2: what is the experimental unit when you compare two regimes: the episode, or the trained policy?
- Section 4: success with Wilson intervals per policy, and the range over training seeds. Why must you not pool all seeds into one Wilson interval?
- Section 4: the one-factor-at-a-time rows. Which gap source explains the drop?
- Section 5: does wide beat narrow? Compare each policy's success on its own training range, then look at the 4x regime.
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, and the root cause in one sentence.
- Section 7: what did 8 s of identification data buy? Compare it with a wider range.
- Section 7: apply your numbers to Incident WM6.1. Which symptom points to timing rather than friction?
- Section 8: state that this is sim-to-sim transfer, and how many real trials you would need for a half-width of 0.1.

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
