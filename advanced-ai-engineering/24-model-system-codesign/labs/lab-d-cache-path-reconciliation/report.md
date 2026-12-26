# Lab Report — Module 24, LAB D: Runtime Cache-Path Reconciliation

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

Pin for every source answer: `vllm-project/vllm` at `25b0add7b8a1c944d5c4e364f2de6aa82497a2ad`. Mark each answer *static* or *executed*. If you did not open the file, write "not verified".

Predictions and numbers:

- Section 1: page bytes, bytes per block, `num_blocks` and concurrency for Qwen2.5-72B at TP 8 and 16, block sizes 16 and 64, with 68 GiB usable per GPU. Predict the direction of the residual.
- Section 1: KV bytes per token over the whole TP group at TP 8 and at TP 16.
- Section 4: one row per record: predicted, memory part, unexplained part, reported.
- Section 5: two records do not reconcile with the configured values. For each, give the implied bytes per block, the ratio to yours, and one or more causes that fit. What evidence would separate the causes?
- Section 6: the uniform formula on the MLA record. How far off is it, and in which direction?
- Section 6: `max_model_len` 8,192 against 32,768 on the same pool. What changes, what does not, and which number may you use to compare architectures?

Source trace (record for each hop: file, symbol, inputs, output, architecture field that reaches it):

- T1. `GPUModelRunner.get_kv_cache_spec`: how is each layer's spec collected?
- T2. `Qwen2Attention.__init__`: where are local KV heads computed, and what is checked in each branch?
- T3. `Attention.get_kv_cache_spec` and `AttentionSpec.state_content_size_bytes`: which head count and sizes arrive here?
- T4. `MLAAttention.__init__` and `MLAAttention.get_kv_cache_spec`: where do `head_size`, `num_kv_heads=1` and `head_size_v=0` come from? When is `state_content_bytes` replaced?
- T5. `_apply_alignment_padding`: what does it round, to what, and when is it used?
- T6. `_get_kv_cache_bytes_per_block`, `get_kv_cache_config_from_groups`, `get_max_concurrency_for_kv_cache_config`: check the three formulas in `pages.py` against the source. List every difference.
- T7. Does each TP rank keep the full MLA latent? The README does not say. Quote the line that decides it.
- T8. Name one place where the runtime's capacity number would mislead an architecture comparison, and why.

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
