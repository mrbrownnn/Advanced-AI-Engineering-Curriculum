# Lab Report — Module 06, LAB A: Sequential Budget Sweep and Faithfulness Probe

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: `lam`, `min-effect`, and one stratum and budget step where you expect utility to fall. Which strata do you expect not to benefit from a rationale at all?
- Parser specification: the rules for truncation, repeated markers, number formats and invalid text. Which test covers each rule?
- Budget curves: for each revision and stratum, the best budget by accuracy and by utility, with intervals. Are they the same?
- For one step that loses utility: how many items were gained and lost? Did answers get worse, or only cost more?
- Many budget steps were tested. How many would you expect to look significant by chance, and which step did you pre-register?
- Probe: acknowledgement rate with its numerator and denominator, the no-cue repeat rate, and the excess follow rate, for both decoders.
- State what the probe cannot establish about the model's computation.
- Attach the effective stopping-criteria list for one run (Section 09 source trace). Mark each entry static or executed, and as a resource stop or not.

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
