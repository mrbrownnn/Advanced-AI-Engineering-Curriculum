# Lab Report — Speech Module 13, LAB B: Endpointing and VAD Debounce Sweep

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the per-turn cut-off rate of a 500 ms delay for typical callers. Write down which tau you put into the formula, and why.
- Section 1: predict whether a learned policy beats a fixed timeout at equal median t_eot, at equal mean, and at equal p95. Predict the same for cues that carry no information.
- Section 2: which VAD settings did you use to measure the pauses, and which to serve? Why must they match?
- Section 4: the pause survival curve, true and as seen by the VAD, for three stop settings.
- Section 4: predicted against measured P_cut for each population. Where does the independence formula miss, and in which direction?
- Section 5: at cue scale 0 the learned policy still beats a fixed timeout at equal median. Explain how that is possible.
- Section 6: hesitant callers, telephony dips, fillers, background TV: which number showed the problem, and which number hid it?
- Section 7: choose one setting for a phone line. Give delay, start, stop, the expected cut-off rate, median and p95 t_eot, and the shortest answer that the VAD can still hear.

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
