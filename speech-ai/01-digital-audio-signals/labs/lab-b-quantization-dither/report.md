# Lab Report — Speech Module 01, LAB B: Quantization, Dither, and Feature-Dither Parity

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the measured SQNR for 8, 12, and 16 bits with a sine of amplitude exactly 1. Is the largest code reachable? State the gap to the formula that would falsify "within 0.5 dB".
- Section 1: predict in which frame-level bins features with and without dither differ, and name one reason why a loud frame could still change.
- Section 4: SQNR against the formula for both amplitudes, with the saturated fraction.
- Section 4: total error, flatness, and harmonic lines at -80 dBFS for no dither, RPDF, and TPDF. At which level does the uniform-error model start to fail?
- Section 4: the L2 distance per level bin for the three setups, next to the count of floored frames.
- Section 5: with float input and dither off, how many frames already sit on the floor? What does that do to the comparison you planned?
- Section 6: the same constant 1.0 on two input scales. Give the noise level in dBFS for each, and the check you would add to the extractor.
- Section 7: which measurement separates "dither changed the features" from "the floor hid the features"?
- Section 8: why does a feature distance not tell you the effect on word errors?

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
