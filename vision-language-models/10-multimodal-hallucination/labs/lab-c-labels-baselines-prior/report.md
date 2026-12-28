# Lab Report — Vision-Language Module 10, LAB C: Labels, Baselines and the Language Prior

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict which share of the accuracy above the constant answer survives with 75% of the image tokens dropped, and which with no image.
- Section 1: will FP or FN agree more often with the blind answer? Which yes-ratio of the blind model did you assume?
- Section 2: which condition do you call "blind", and why is it neutral?
- Section 4: rows, label counts, hash prefix and best constant answer for every file you score.
- Section 4: ranks on both label sets, and the paired interval of the closest pair. Which rank changes would you defend?
- Section 4: rho_retain and the retained share above the constant answer, side by side.
- Section 5: agreement of FP and FN with the blind answer, each next to its base rate. What is left of the difference?
- Section 6: what the short copy does to the baseline and to the ranks.
- Section 6: the caption of each "blank" image, and how the override rate depends on the choice.
- Section 7: which wrong answers on conflict images are not the prior? What else could produce them?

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
