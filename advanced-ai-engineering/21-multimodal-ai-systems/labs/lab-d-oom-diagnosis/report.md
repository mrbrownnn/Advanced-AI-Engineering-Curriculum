# Lab Report — Module 21, LAB D: Discriminating Diagnosis of a Multimodal OOM

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Lab prompts (predicted effect of each change, per true cause):

| change \\ true cause | encoder work | padding | capacity | engine allocation | fragmentation | host |
|---|---|---|---|---|---|---|
| half the patches | | | | | | |
| uniform shapes | | | | | | |
| double KV capacity | | | | | | |
| small KV blocks | | | | | | |
| fresh process | | | | | | |
| 4x CPU workers | | | | | | |

- Which three measurements you would collect first, and why.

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

- Per case: supported causes, the signal, the intervention result, and what you rejected.
- A case where the signature fires but the change does nothing; a case where a change works
  but its hypothesis is wrong.

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

- Did each signal move only under its own intervention? What does that say about CLM-012?

What this result does **not** support. Under which workload would the
conclusion change?
