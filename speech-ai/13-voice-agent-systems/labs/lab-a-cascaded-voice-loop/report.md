# Lab Report — Speech Module 13, LAB A: Instrumented Cascaded Voice Loop

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: write your own hand budget with the numbers in `services.Profile` before you run. Which stage is largest, and in which cell do you expect the LLM to become the bottleneck?
- Section 1: predict p95 turn latency of the base cell. State how you got it from the stage numbers.
- Section 2: which clock does each event use, and how do you know that the device time and the server time are comparable? What changes on real hardware?
- Section 4: the waterfall table (p50 and p95 by stage), the cut-off count beside every latency, and the sum of stage p50s and p95s next to the measured turn percentiles.
- Section 5: in which cells does "endpointing plus first-chunk wait exceed TTFT" fail? What does that say about the claim?
- Section 6: for the long first sentence, the cold LLM and the slow network: which stage grew, and did p50 or p95 show it?
- Section 7: a colleague reports that tau = 250 ms "improves p50 by 200 ms at no cost". Use the cut-off column to answer.
- Section 7: cut turns have no latency. How does leaving them out bias the comparison between tau values?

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
