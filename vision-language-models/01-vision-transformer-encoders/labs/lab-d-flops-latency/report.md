# Lab Report — Vision-Language Module 01, LAB D: Predicted FLOPs versus Measured Encoder Latency

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the exponent d log(time) / d log(FLOPs) for the steps 4-16, 196-576 and 1024-1936 tokens. Give a number for each attention backend.
- Section 1: two encoders with 576 tokens each. Predict the time ratio from the architecture in `fixtures/encoders.py`, before you see its FLOPs.
- Section 2: what counts as an independent run here? What do 20 runs in one process not tell you?
- Section 3: also record the CPU model, the thread count, and the load of the machine.
- Section 4: median and spread against predicted FLOPs, one curve per backend, on log axes. Mark the tokens where FLOPs cross over.
- Section 5: at large N, is the exponent 1, below 1, or above 1? Does the answer depend on the backend? Use the peak-memory column in your explanation.
- Section 5: attention's share of time against its share of FLOPs. Which is larger, and why?
- Section 6: the switched-backend curve. Without `find_mixed_conditions`, what story would you have told about N = 576 to 1024?
- Section 8: what would change on a GPU? Name two effects this CPU run cannot show.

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
