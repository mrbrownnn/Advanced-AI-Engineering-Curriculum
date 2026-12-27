# Lab Report — Speech Module 04, LAB D: Semantic versus Acoustic Level Probe

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict phone and speaker accuracy of level 1 and level 4 for each codec. State chance for both.
- Section 1: predict which codec has the lowest phone error and which the lowest RMSE when all four levels are decoded.
- Section 2: what is the independent unit for the phone probe, and what for the speaker probe? How many do you have?
- Section 4: the probe table with the shuffled floor, and the resynthesis table with both metrics.
- Section 5: is "level 1 beats later levels" evidence for distillation? Look at the codec that has none.
- Section 6: interval by speaker against interval by frame. Which one may you publish, and why?
- Section 7: does the semantic level hide the speaker? Compare its speaker accuracy with chance.
- Section 7: compare the split codec with the single stack. Does the result agree with Moshi's? What is missing here that Moshi's argument needs?
- Section 8: which of your conclusions depend on how the teacher was built?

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
