# Lab Report — Module 07, LAB B: Calibration Under Controlled Shift

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Define each confidence before you score it: which event, which population, which construction.
- Before running: predict the sign of the Brier gain and of the NLL gain from the frozen temperature for each of the five shifts, with one sentence of mechanism each.
- Shift matrix: a table of shift by metric gain with intervals. Where did the gain survive, vanish, or reverse?
- Which items make the self-reported NLL infinite? What changes when you clip, and why must you report the clip value?
- Show two signals with nearly equal ECE and different utility. Which property separates them?
- Per-language gap of the scaled confidence, in-distribution. Can any single temperature fix both languages?
- Rerun ECE with two bins and with ten bins. Which conclusions change? Do the proper-score conclusions change?
- Scaling a multi-class softmax kept every predicted answer. Did it keep the AUROC of the confidence exactly? Explain.
- Source trace (README §05, pinned revision): which symbols keep per-step scores? What does `compute_transition_scores` gather, and what does it optionally apply? Name the missing steps between that number and a probability that the answer is correct.
- Recalibration trigger: which statistic would you monitor, at which threshold, with which labels, and which component changes force a refit without waiting for data?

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
