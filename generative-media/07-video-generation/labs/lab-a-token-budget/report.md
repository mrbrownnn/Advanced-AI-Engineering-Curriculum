# Lab Report — Module 07, LAB A: Token Budget and Attention Pattern Bench

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the exponent of T for full and factored attention at S = 16 and at S = 256. Say at which S you expect kernel overhead to stop mattering.
- Section 1: predict the payload error of the three layer orders for each kind of motion.
- Section 2: the machine, the thread count, what else was running, and how you summarise repeated calls.
- Section 4: T, S, N, entries and FLOPs for one request of your choice, by hand and by calculator.
- Section 4: measured exponent, exponent of the entry formula, and time per entry, for each S.
- Section 4: the clip duration where attention overtakes the linear layers, for 8, 16 and 24 fps.
- Section 5: is "close to T" exact for factored attention? Use the entry formula at S = 16 to answer.
- Section 6: the impulse map of the wrong reshape next to the correct one. Which test in your own project would have caught it?
- Section 7: which layer order failed on independent motion, and at which hop is the information lost?
- Section 7: with your own guess for communication time, when do 4 GPUs stop being faster than 1?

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
