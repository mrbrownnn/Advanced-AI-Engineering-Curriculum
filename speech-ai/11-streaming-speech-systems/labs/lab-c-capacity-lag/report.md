# Lab Report — Speech Module 11, LAB C: Capacity and Lag Slope Under Load

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: read the constants in `load.py`. Estimate t_e, t_d and RTF of one stream at C = 0.25, 0.5, 1 and 2 s, then N_max, and the lag slope at N_max + 1.
- Section 1: is total load at N_max + 1 always above 1? Compute it for each C before you predict a slope.
- Section 2: state your rule for "the lag is flat", and which clock is on the x axis of your slope.
- Section 4: a table of C, t_e, t_d, RTF, predicted N_max, largest N with a flat lag, and slope against prediction.
- Section 4: slope against arrival time and against display time for one overloaded cell. Derive the ratio between them.
- Section 5: where is the predicted capacity more than one stream away from the largest flat N? Is that an error of the formula or its purpose?
- Section 6: the planted bug: the one-stream measurement that exposed it, the part of the service time that grew, the root cause in one sentence, and why the buffer length on the dashboard looked fine.
- Section 6: batching: which batch wait helps, which only adds delay, and at which load.
- Section 7: use your results to answer Incident 11.1: which three measurements separate saturation, a leak, and a disabled VAD gate?
- Section 7: a client that takes all waiting audio never shows a growing lag. What should you alert on instead?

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
