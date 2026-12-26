# Lab Report — Module 20, LAB D: Disaggregation and KV Transfer

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for 8,000-token prompts at 3.5 and 5 requests/s and links of 10 and 40 GB/s, compute the link load first. Then predict which side wins on goodput under a strict TPOT.
- Section 1: predict the tail of a sequential and a layer-wise transfer for 64 MiB on your machine.
- Section 2: both sides are tuned on one trace and compared on others. What would happen to the comparison if only one side were tuned?
- Section 4: the transfer table, labelled **measured, two local CPU processes, not representative of GPU or network links**, with model values next to it.
- Section 4: the goodput table and the TTFT parts, labelled **simulated**.
- Section 5: state CLM-027 as two separate claims (long prompts with strict TPOT; short prompts with tight TTFT). Judge each one, and name the cells it does not cover.
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and the decision it would have caused.
- Section 6: the failure share at which disaggregation loses its benefit, and the session rate at which resending the history does.
- Section 7, Incident 20.1: which symptoms can link saturation explain, which can failed KV loads explain, and which symptom needs another cause? Name one test that separates the two.
- Section 7, source trace at vLLM commit `863475eb9cd78ae6a4a22f1b90df7fe85e0af438` (static reading of `vllm/distributed/kv_transfer/kv_connector/v1/base.py::KVConnectorBase_V1`):
  1. Which methods run on the scheduler side and which on the worker side?
  2. What does `get_num_new_matched_tokens` report, what must it not count, and what does `None` mean?
  3. Which method can take ownership of blocks after a request ends, and why is this needed?
  4. Which method reports failed loads? Map it to `failed` in your simulator, and say what your simulator assumes about recovery.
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
