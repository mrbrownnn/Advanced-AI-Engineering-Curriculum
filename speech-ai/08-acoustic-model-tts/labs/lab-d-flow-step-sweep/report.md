# Lab Report — Module 08, LAB D: Flow-Matching Step, Guidance, and Schedule Sweep

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict which score degrades first as steps fall from 32 to 1, without guidance and with guidance 2.
- Section 1: predict the content error and the similarity of one unguided step, using the worked example of Lesson 8.6.
- Section 2: the exact velocity field removes training error. Which failures of a real model can this experiment therefore not show?
- Section 4: the sweep table with network predictions, and the paired changes with their standard errors.
- Section 5: is a similarity above that of the real tokens good news? Explain with the distance to the nearest mode.
- Section 5: judge the two parts of the hypothesis separately: the order of degradation, and the role of first-step guidance.
- Section 6: the four breaks, with the first two grid points for the 7-step table with and without sway.
- Section 7: choose a setting under a budget of 16 predictions per token and defend it with all three scores.
- Section 8: which result would you expect to change on F5-TTS, and which measurement would show it?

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
