# Lab Report — Module 20, LAB A: Placement Plan, Router, and Failure Domains

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the goodput of affinity and bounded affinity at skew 1.8 and 100 requests/s, from the capacity of one replica. Also predict one cell where pure affinity wins, and say why.
- Section 2: the 24 prefixes always hash to the same homes. What does that do to your effective `n`?
- Section 4: your placement table for the 70B model: g_min, legal TP, payload per GPU in GiB, headroom, failure domains.
- Section 4: goodput, p99 TTFT, hit rate and largest load share for each policy, with the spread over seeds.
- Section 5: hit rate is almost the same for both affinity policies. What does that say about hit rate as a routing metric?
- Section 6: the condition under which pure affinity wins, in terms of skew, load, and the cost of a miss.
- Section 7: which parts of the fault result follow from the model by construction? Which could have come out differently?
- Section 7: spare GPUs that each plan needs to survive one fault at your demand, and the correlated fault that would break this answer.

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
