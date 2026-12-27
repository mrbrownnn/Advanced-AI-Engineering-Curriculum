# Lab Report — Speech Module 09, LAB A: Frame, Sample and Upsampling Accounting

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for 10 s of audio, predict frames and output samples for each configuration and both padding rules. Say where you expect hop x frames to fail, if anywhere.
- Section 1: predict the duration ratio and the pitch ratio of the 240 stack for the waveform path and for the frame-value path.
- Section 4: a table of frames, output samples and output minus input, in samples and in ms.
- Section 5: was "any deviation traces to padding, not the network" right? Name the operation behind each deviation.
- Section 6: how many extra samples does the odd kernel add, and why does it not grow with the frame count? What would it do in a layer that is not the first?
- Section 7: 1,000 clips of 10 s are joined. How far is the audio from the captions at the end for each padding rule, if nobody trims?
- Section 7: receptive field in ms for 3 and 4 WaveNet blocks at 16 kHz, and the mu-law level of 0.01 against the linear one.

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
