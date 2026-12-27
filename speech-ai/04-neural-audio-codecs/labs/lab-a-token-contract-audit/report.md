# Lab Report — Speech Module 04, LAB A: Token Contract Audit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each codec, name the headline fields (frame rate, bitrate, levels, compression) you expect to differ from the recomputed value, and by how much.
- Section 1: predict the code shape for 1 s, 10 s and 10.003 s of audio for each codec, before any run.
- Section 4: one manifest per codec with r, frame duration, Q, log2 K, B and T, each next to the line of pinned code it comes from.
- Section 4: tokens in the 1 s tensor divided by 1 s, against T. Where does the difference come from?
- Section 5: is the hypothesis a measurement or arithmetic? What could have made it false?
- Section 6: what does each break do: 10.003 s, a bandwidth between supported points, and 32 levels?
- Section 7: which manifest field would you alert on in production, and why is the headline bitrate not enough?
- Section 8: which card values did you confirm in a real checkout, and which did you take from the README?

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
