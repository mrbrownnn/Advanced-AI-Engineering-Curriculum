# Lab Report — Speech Module 10, LAB C: Zero-Shot Cloning Evaluation Under Prompt Control

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the SIM change from 3 s to 10 s and from 10 s to 15 s, and the effect of a noisy prompt and of a wrong transcript on SIM and on WER. For the noisy prompt, make two predictions: SIM measured against the prompt, and SIM measured against a clean enrolment.
- Section 2: write the five Protocol fields of your main result. What is the independent unit for the intervals?
- Section 4: SIM, rho, WER and Delta WER for each prompt cell, always with the ground-truth row.
- Section 4: paired differences with intervals over speakers for every claim you make.
- Section 5: can a system score a SIM above ground truth here? Say why, and what that means for the word "quality".
- Section 5: does a WER below ground truth mean that the system speaks better than the speaker?
- Section 6: swap the SV model. By how much does raw SIM move, and in which cells does the order of systems change?
- Section 7: the 60 s paragraph: what does the whole-file SIM hide?
- Section 8: which conclusions depend on the toy system's design, and which are rules for any evaluation?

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
