# Lab Report — Module 21, LAB B: Padding, Buckets, Encoder Budget, Cache Identity

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Lab prompts:
- CLM-017 per regime and kernel: pass or fail under `fixtures/rules.json`, with the reason.
- Minimum padding reduction and maximum throughput loss you accept: ___ / ___.
- Stale hits and hit rate for a bytes-only key versus your key after the config change.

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

- Sparse arrivals; one 10-image type in a text mix; `max_pixels` change with an unchanged key.
- The planted cache bug: what you logged, what it showed, the fix, and why tests of a fresh
  process would not show it.
- Trace answers (three questions in the lab README), with file and symbol.

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

- How do the verdicts change between the dense and masked kernels, and which one is your system?

What this result does **not** support. Under which workload would the
conclusion change?
