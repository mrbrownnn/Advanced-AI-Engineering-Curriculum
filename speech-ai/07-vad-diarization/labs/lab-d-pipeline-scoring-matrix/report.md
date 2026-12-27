# Lab Report — Speech Module 07, LAB D: Pinned Pipeline Trace and the Scoring Matrix

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each of the four settings, predict the sign of DER(V2) - DER(V1), and how much of the gap survives a 0.5 s collar.
- Section 1: predict which single swap changes confusion the most, and in which direction.
- Section 2: what does this simulation assume about V2? Which results follow from that assumption alone?
- Section 4: the matrix with scorer, collar semantics, overlap rule, and UEM on every row.
- Section 4: hook shapes, the chunk count from the formula, and the number of embeddings against its upper bound.
- Section 5: did any pair change sign? Did confusion move against DER? How large was the opposing change?
- Section 5: DER and the loss of the quietest speaker for the same system. Which one would you show to the customer?
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, the root cause in one sentence, and the systems on which it stays invisible.
- Section 7: decide on Incident 07.1 for this simulation: release, roll back, or swap? Name the component.
- Section 8: which statement about pyannote may you make after this lab? (Think before you write one.)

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
