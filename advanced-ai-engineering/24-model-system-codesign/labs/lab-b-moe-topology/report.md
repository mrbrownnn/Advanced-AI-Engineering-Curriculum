# Lab Report — Module 24, LAB B: Dense versus MoE Topology Simulator

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: use `threshold_bandwidth` with k' = 9 and your own compute estimate to predict the inter-node bandwidth below which the network takes longer than compute (8 nodes, 32 tokens per GPU, no overlap).
- Section 1: predict slow copies per token at node limit 8, 4 and 2 when experts are uniform. Is the ratio between 8 and 4 at least 2? Think about how many nodes 8 random experts really touch, and which node is free.
- Section 1: predict which term binds when one expert is called by most tokens.
- Section 2: name the numbers in `cluster.py` that decide the outcome. All of them are assumed.
- Section 4: threshold bandwidth, slow copies per token, Gamma and TPOT per configuration, with and without overlap. Compare with the dense candidate and say which term its number leaves out.
- Section 5: the screen charges every copy to the slow link. List what it counts that the simulator does not, and the reverse.
- Section 6: the planted bug: the measurement that exposed it, planned and delivered Gamma, the root cause in one sentence, and Gamma after the fix.
- Section 6: with one hot expert, is node-limited routing sufficient? Which tier and which device carry the load?
- Section 7: after the fix, compare redundancy at node limit 8 and at node limit 2. Planned Gamma is the same. Why is measured Gamma not?
- Section 7: redundant copies cost something even when nothing is hot. Which term grows?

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
