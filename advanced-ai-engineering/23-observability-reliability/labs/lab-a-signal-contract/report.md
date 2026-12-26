# Lab Report — Module 23, LAB A: Signal Contract and Pinned Source Trace

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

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

## A1 SIGNAL CONTRACTS

Fill one row each for: logical request span, attempt event/span, evaluation event,
offered-request counter.

| Signal | Start and end clock | Population (what can be missing) | Units | Aggregation | Terminal states | Revision |
|---|---|---|---|---|---|---|

Worked check (Lesson 23.1 inputs): derive client time to first chunk, client mean chunk gap
and server TPOT. Say why none of them gives server TTFT from client TTFC.

## A2 PINNED SOURCE TRACE

Use only the revisions pinned in the module README §05. For each answer give commit, file
and symbol, or write "not established". Static reading only: say so.

1. Which core semantic-conventions commit marks the GenAI definitions moved/deprecated?
2. At the pinned GenAI conventions commit, which `model/gen-ai/` files did you open, and
   what stability level do the spans, metrics, events and attributes carry?
3. Which of those define the logical client span and the attempt detail? Quote the lines.
4. In the collector-contrib pin, what defaults does
   `processor/tailsamplingprocessor::createDefaultConfig` set for decision wait and number
   of traces? What does the pinned README document about eviction and late spans?
5. Which revision string will your production mapping record, and who updates it?
