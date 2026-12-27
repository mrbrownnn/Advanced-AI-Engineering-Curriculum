# Lab Report — Speech Module 07, LAB A: VAD State Machine and Window-Size Replay

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the AUC of each protocol arm relative to native 32 ms. Which costs more, zero padding or a state reset at every window?
- Section 1: predict the segments of the Lesson 7.1 track for `min_silence_ms=50` and for one threshold, in samples, before you run your code.
- Section 2: which arm shares its scores with the reference? What does that do to the hypothesis test?
- Section 4: a table with window, state policy, AUC, detection error rate, prior, and all-speech F1.
- Section 4: the quantized duration rules in frames and in ms, for your window and sample rate.
- Section 5: is the loss at 20 ms one effect or several? Give the size of each.
- Section 6: for each of the four breaks, the number that shows it and a number that hides it.
- Section 7: a caller says "no" and the VAD drops it. Name the one parameter to change, its smallest effective step, and what gets worse.
- Section 8: what would you have to run to say anything about Silero?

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
