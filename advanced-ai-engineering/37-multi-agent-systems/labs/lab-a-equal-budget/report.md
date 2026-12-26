# Lab Report — Module 37, LAB A: Equal-Budget Baseline and the Capability Ceiling

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for independent and for chain tasks, predict the sign and size of MAS minus native and MAS minus matched.
- Section 2: the minimum practically important difference, stated before running. What does the matched arm spend its extra tokens on, and why that?
- Section 4: per task type, the cells where the multi-agent arm wins, ties, and loses against the matched arm. Include calls, cost per success, and wall time.
- Section 4: does a higher native success level shrink the multi-agent gain here? Do not assume a 45% threshold; report what you measured.
- Section 5: was the chain-task falsifier of the spec triggered (MAS still beats matched outside the interval)? In which cells?
- Section 6: requested versus measured tokens under the cap, and how much the reported gain changed.
- Section 7: for one winning cell, which of spend, fresh context, or parallel breadth explains it? Change one parameter in `world.Setup` to discriminate.
- Section 8: which conclusions follow from the solver's formula by construction, and which needed the measurement?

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
