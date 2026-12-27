# Lab Report — Module 07, LAB B: Temporal Artifact Localization

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the spike ratio with 3-latent decode chunks, for the passing square and for the still square.
- Section 1: predict the mean drift after 12 and after 25 calls for each conditioning path. State what result would show that the growth is not linear.
- Section 2: which stages are held fixed in each comparison, and what the unit of replication is for drift (frames, calls, or seeds).
- Section 4: the computed boundaries next to the frames where the curve jumps, for one chunk size.
- Section 4: b and sigma per path and overlap, with the seed count. Which of the two does a longer overlap change, and why?
- Section 5: where did a boundary exist without a spike? What does that say about a test clip with no motion?
- Section 6: the planted bug: the measurement that exposed it, the first wrong frame, the root cause in one sentence, and why the static-region metric could not see it.
- Section 7: chunk seams and extension boundaries can fall on the same frames. Which experiment separates them?
- Section 7: a cross-fade removed the spikes. Would you call the clip fixed? Which number do you monitor in production?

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
