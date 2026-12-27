# Lab Report — Module 02, LAB A: Toy 2-D Diffusion From Scratch

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each break, predict the sign of the location error and whether the spread grows or shrinks. Name the break you expect to be harmless, if any.
- Section 2: state the three contracts of the model under test: schedule, target, sampler.
- Section 4: for both schedules, the terminal alpha-bar, the first step with SNR below 1, and the number of steps with alpha-bar below 0.01.
- Section 4: the loss per bucket beside the lowest possible loss. In which bucket is the network furthest from it, and what does the raw loss alone suggest?
- Section 4: the break table with distance, location error, spread ratio and `near a mode`, for the perfect and the trained model.
- Section 5: which break did not match the hypothesis (systematic wrong location or spread, not random noise)?
- Section 6: which breaks leave single points looking fine? What does that mean for checking a few favourite images?
- Section 7: Incident GM2.1: which break looks most like gray, low-contrast images? Name one measurement that separates it from the runner-up.
- Section 7: which fields does your guard compare, and which fault from this lab would it still miss?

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
