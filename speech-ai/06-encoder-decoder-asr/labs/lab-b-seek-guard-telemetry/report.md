# Lab Report — Speech Module 06, LAB B: Long-Form Seek and Guard Telemetry

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: three predictions, one per part of the hypothesis. (1) Insertions per window above and below no-speech 0.6. (2) How silent-region insertions and short-reply deletions move as the VAD onset goes 0.3, 0.5, 0.7. (3) Can the silence guard fire on a window that is not skipped?
- Section 1: which row of the ablation do you expect to move WER most, and which row not at all?
- Section 4: the insertion table with the number of windows in each group. A count without its denominator is not concentration.
- Section 4: one trace of at least five consecutive windows: seek, advance, overlap, temperature, prompt length, skip.
- Section 5: count the reference words inside skipped windows. Who pays for the skip rule?
- Section 6: the planted bug: the log column that exposed it, the expected and observed value, the root cause in one sentence, and the effect on the next window.
- Section 7: for one invented phrase that passed every guard, list the value of each signal. Which guard could have caught it, and what would that guard also delete?
- Section 8: name the entries of `Assume` that decide your answer to each part of the hypothesis. What would you log on a real runtime to replace them?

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
