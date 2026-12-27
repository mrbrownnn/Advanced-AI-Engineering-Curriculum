# Lab Report — Module 08, LAB C: Duration Control and MAS by Hand and in Code

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for the four-symbol example, compute by hand the frames of all three rules at 0.5. Then predict the achieved ratio of each rule at 0.8 and at 1.2 on many sentences.
- Section 1: the hypothesis says that FastSpeech 2 delivers a smaller change than requested. Say what "smaller change" means for a control below 1.
- Section 4: the table of achieved ratios and zero-frame shares, with the assumed share of short symbols.
- Section 4: MAS error by condition. How many of the 40 laughter frames landed on the two neighbours?
- Section 5: judge the hypothesis separately for controls above 1, below 1, and equal to 2.
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and which utterances it hurts most.
- Section 7: where would you put the rounding so that the control is proportional? What does it cost?
- Section 8: the model trained on the wrong targets still talks. Which symptom would a listener report?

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
