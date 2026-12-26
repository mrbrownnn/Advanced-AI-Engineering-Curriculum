# Lab Report — Module 24, LAB C: Bottleneck Transition Sweep and Conditional Cost Sensitivity

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: from the Lesson 24.3 screen, name the limiter for GQA at 24 and at 12 TB/s with a scheduler cap of 128, and the largest batch that keeps 40 ms at 12 TB/s.
- Section 1: predict the ratio of SLO-goodput, GQA over MHA, on the mixed chat and document service. Write one number, not "less than 8".
- Section 1: predict the inter-node bandwidth at which the MoE candidate becomes cheaper than GQA, for a price ratio of 2. First use the synthetic line of Lesson 24.6, then say whether you expect the simulated service to agree.
- Section 2: which effects does the simulator contain that the screen does not? Which does neither contain?
- Section 4: predicted and observed limiter per cap for both bandwidths, with P95 TPOT and requests per second within the limit.
- Section 4: goodput with its interval, replicas and cost per million at both ends. State the price, the gate assumption and the target load next to every cost.
- Section 5: compare the limiter in the decode-only sweep with the resource that raised goodput when you relaxed it. Do they name the same thing? Explain.
- Section 6: at 12 TB/s, did requests within 40 ms ever come from a batch above the predicted ceiling? If the measured ceiling is lower than 124, what takes the difference?
- Section 7: the switching bandwidth in each scenario. If there is none, say what that means and what it does not mean.
- Section 7: does one candidate dominate the other in every scenario? Name the scenario that changes the verdict and the guardrail you would monitor.
- Section 8: which of your numbers would you put in a budget request, and what would you measure first?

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
