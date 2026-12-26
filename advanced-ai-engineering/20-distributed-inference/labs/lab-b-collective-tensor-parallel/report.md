# Lab Report — Module 20, LAB B: Collective Cost and Tensor Parallelism

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict alpha and B_bus for two processes on your own machine, and the share of a step spent in all-reduce. Give ranges.
- Section 2: what is the experimental unit for a claim about alpha: a repetition, or a launch of the processes? How many do you have?
- Section 3: add the backend, the rank count, the threads per rank, and the load on the machine (`uptime`).
- Section 4: table of measured time, fitted time and error per size, labelled **measured, local CPU processes, not representative of GPU links**.
- Section 4: parity error of the sharded step. Why is it not exactly zero in float32?
- Section 5: is all-reduce time at 256 KiB within 2x of alpha? At 1 MiB? Is "decode-sized" a fact about the message or about the link?
- Section 5: compare the predicted communication time with the `plain` and the `aligned` measurement. What is in the first that is not in the second?
- Section 6: put the bias on every rank. Predict the error for n = 2 and n = 4 before you run it.
- Section 7: CLM-026. From `run_link_grid.py`, which link would make cross-node TP8 match TP4 on step time? On tokens per second? Why are these different questions?
- Section 7, source trace at vLLM commit `863475eb9cd78ae6a4a22f1b90df7fe85e0af438` (static reading):
  1. In `vllm/model_executor/layers/linear.py`, under which condition does `ColumnParallelLinear.forward` communicate? And `RowParallelLinear.forward`?
  2. On which rank is the row-parallel bias applied, and why?
  3. Follow `tensor_model_parallel_all_reduce` to `GroupCoordinator.all_reduce`. What happens when the world size is 1?
  4. In which order does `initialize_model_parallel` lay out the ranks? What does that say, and not say, about which node a TP group lives on?
  5. List what your reading did not establish.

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
