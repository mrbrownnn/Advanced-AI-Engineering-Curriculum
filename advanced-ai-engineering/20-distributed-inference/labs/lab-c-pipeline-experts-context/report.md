# Lab Report — Module 20, LAB C: Forward-Only Pipeline, Expert Skew, and Context Blocks

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for stages of 6, 6, 6 and 9 ms and hops of 0.5 ms, predict cycle, throughput and utilization for m = 1 to 5. Then predict what a 20 ms prefill chunk on 20% of the batch-steps does to the cycle at m = 4.
- Section 1: how much will one copy of the hottest expert lower the worst rank load when popularity follows a Zipf curve? Give a number.
- Section 2: which of the three parts can falsify something, and which only checks that two forms of the same model agree?
- Section 4: the ring table, simulator against formula, with the largest difference.
- Section 4: slowdown against the number of copies, on the batch used to choose the copies and after popularity drift.
- Section 5: where did "in proportion to the split" fail? Name the load that remained on the hot rank and the rank that became the new worst.
- Section 6: the mixed-work table. Why is the formula exact at chunk share 0 and 1, and at m = 1, and wrong between them? Explain with one drawn timeline.
- Section 7: rebalance the 5, 8, 5 ms pipeline. What is the best cycle at m = 3 if layers can move freely?
- Section 7: for which block size does compute hide the exchange at 10, 50 and 200 GB/s? Why does the exchange also set a limit on the number of ranks?
- Section 8: confirm that your timeline has no backward work, and say why (p-1)/m does not describe it.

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
