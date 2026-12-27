# Lab Report — Speech Module 13, LAB C: Barge-In and Echo Stress Test

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict false stops per minute without AEC, and with AEC at 200 ms and 500 ms. Predict L_stop for each, term by term.
- Section 1: which of the seven situations in `scene.SCRIPT` will AEC not help with? Say why before you run.
- Section 2: what is a "false stop" in this lab, and what would you have to label by hand to count it on real calls?
- Section 4: false stops by situation, L_stop as detect + cancel + flush, completed replies, history error in words, and orphan time, for every cell.
- Section 5: did false stops fall "near zero" with AEC and 200 ms? Separate stops caused by echo from stops caused by other sounds.
- Section 6: the planted bug: the replies in which history and recording disagree, what they have in common, the root cause in one sentence, and the measurement after your fix.
- Section 6: the reference that arrives 60 ms late: AEC is "on". Which log would show an operator that it does nothing?
- Section 7: choose a setting for a kiosk and one for a headset. What does each give up?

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
