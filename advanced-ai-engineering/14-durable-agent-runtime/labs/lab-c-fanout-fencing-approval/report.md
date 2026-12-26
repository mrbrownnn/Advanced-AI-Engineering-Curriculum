# Lab Report — Module 14, LAB C: Parallelism, Fencing, and Durable HITL

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict for each of the three stale-write placements, with and without barrier, whether a fenced resource accepts it.
- Join state machine: draw states and transitions from your code. For any-of, quorum, all-of give decision time and attempted work, with and without cancellation.
- Fencing trace: the epoch advance step by step, fenced and unfenced. What remains unprotected after your barrier (think about several resources, and writes already accepted)?
- Approval audit: paste the audit rows. What does each accepted decision bind to?
- History growth: a curve over the number of children, with events per attempt, payload size and retention declared. Label every value measured (toy) or synthetic. Explain why your journal's events per attempt differ from the lesson's assumed 6.
- A quorum join cancels the rest. What must you do if a cancelled child already performed an external effect?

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
