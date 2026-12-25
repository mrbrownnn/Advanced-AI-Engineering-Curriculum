# Lab Report — Module 12, LAB A: Deterministic Loop and Budget Guard

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: your false-stop tolerance, the detector window you would ship, and the predicted calls saved and false stops for windows 2, 4, 8 and 12.
- Your transition table. Which edges leave `EFFECT_UNKNOWN`, and why is there none to `SUCCEEDED`?
- Ledger: replay Example B with a cost limit of 0.20 USD. At which row does the trace first change?
- False stops by task kind: which kinds cause them, and which evidence would have told them apart from real stalls?
- Compare `repeat_6` with a state-delta window of similar false-stop rate. What does the repetition count confuse?
- BREAK: what you logged, what R was with nothing in flight, the root cause in one sentence, and why `C + R <= B` never failed.
- Which of your limits are hard and which are estimates?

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
