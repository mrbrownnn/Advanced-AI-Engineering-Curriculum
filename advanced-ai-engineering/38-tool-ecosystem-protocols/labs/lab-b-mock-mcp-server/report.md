# Lab Report — Module 38, LAB B: Mock MCP Server: Versions, Caching, Subscriptions, Ordering

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the stale fraction at TTL 300 s for each change rate, for the periodic, lazy, and push arms. Say what would falsify CLM-068 (push far below TTL) and CLM-058 (TTL matches the formula).
- Predict which arms will disagree with the formula, and in which direction.
- Era table: for modern, legacy, and dual-era servers give the first request, the response, the cache key, and the action on -32022. Attach your -32022 test log.
- Ordering: mean reusable tokens for deterministic and shuffled servers.
- Pin and schema: what detected the description edit; your classification of each change with its direction.
- Dropped write: outcome and effect count per policy.
- BREAK: the planted bug in `starter/bugged_cache.py`: the measurement you used, the symptom, the root cause in one sentence, and which of your earlier tests would not have caught it.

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
