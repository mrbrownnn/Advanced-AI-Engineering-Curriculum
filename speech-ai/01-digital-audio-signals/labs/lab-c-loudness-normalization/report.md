# Lab Report — Speech Module 01, LAB C: Loudness Meter Parity and Normalization Safety

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the largest disagreement between the two filter sets at 48 kHz, and what happens if the 48 kHz table is used on 16 kHz audio.
- Section 1: predict gated minus ungated loudness for 25%, 50%, 60%, and 75% silence. Which formula gives it, and is "more than 3 dB above half silence" then a discovery or a consequence?
- Section 1: predict which costs more symbol errors on the toy recogniser: 6 dB less gain or 1% clipping. State the feature normalization you assume.
- Section 4: the hand calculation of Lesson 1.5 next to your `gated_loudness` output, with both thresholds.
- Section 4: per target and limiter setting: clips a naive gain would clip, actions taken, worst true peak, and clips that missed the target.
- Section 5: the third part of the hypothesis was written for a real recogniser. What do the two toy recognisers say, and why do they disagree?
- Section 6: the error for a 300 ms clip and an int16 array. What would each become if the meter returned a number instead?
- Section 6: input and output loudness of two copies 9 dB apart after the Emilia-style step. What should the data card call that step?
- Section 7: a capped clip misses its target and a limited clip is distorted for a few milliseconds. Which one do you ship for ASR and for TTS, and what do you log?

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
