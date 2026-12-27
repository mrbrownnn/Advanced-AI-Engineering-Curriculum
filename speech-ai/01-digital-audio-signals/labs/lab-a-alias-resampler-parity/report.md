# Lab Report — Speech Module 01, LAB A: Alias and Resampler Parity

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the peak frequency of every case in `run_alias.py` that has no filter. Then predict, for 44.1 -> 16 kHz, the mean level at 7.3-7.9 kHz for the torchaudio-hann and kaiser_best presets, and which one lets more of an 8.5 kHz tone fold back.
- Section 1: does converting 48 -> 44.1 -> 16 kHz lose more at 7.5 kHz than 48 -> 16 kHz? Give a number and the mechanism.
- Section 4: the table of designed cutoff, -1 dB edge, -6 dB edge, and the two alias levels for all five presets at 44.1 kHz.
- Section 4: the largest sample difference on speech-like audio, in int16 steps, between two "correct" presets.
- Section 5: which quantity does the cutoff formula of Lesson 1.3 predict well, and which question does it not answer?
- Section 6: the 30 kHz tone taken from 96 kHz to 44.1 kHz with no filter. Where is the peak, what else appears, and why does an integer ratio not show it?
- Section 6: compare the empty band of the upsampled clip with the native clip. What is still there above 4.5 kHz, and where does it come from?
- Section 8: which numbers must be repeated with the real libraries before you may write their names in a report?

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
