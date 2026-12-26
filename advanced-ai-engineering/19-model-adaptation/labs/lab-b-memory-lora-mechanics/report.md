# Lab Report — Module 19, LAB B: Memory and LoRA Mechanics

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the state bytes of full, LoRA (r = 4, all linear layers), and QLoRA training of the toy model before you run it. It has 102,528 parameters; 81,920 of them sit in the 14 linear layers of the blocks. Then predict which of the two, states or activations, is larger at length 64.
- Section 1: predict the order of the five settings in `run_mechanics.py` by held-out accuracy.
- Section 4: the inventory by dtype before and after the first optimizer step. Which group appears only after it?
- Section 4: activations plus workspace at length 16 and 64, with and without checkpointing. Explain why LoRA barely changes this column.
- Section 4: merge parity in fp32 and bf16, with the tolerance you declared before the run.
- Section 6: rank 4 to 16 with alpha fixed. Report scaling, update norm, and accuracy for three seeds. Can you separate "more rank" from "less scale"? Which run helps?
- Section 6: default targets (`q_proj`, `v_proj`) against all linear layers at the same parameter count. What does your result say, and for which task and budget only?
- Section 6: an adapter trained on a 4-bit base and merged into a 16-bit base. Separate the error of the merge arithmetic from the error of the changed base.

**Source trace** (Lesson 19.3; `huggingface/peft` at commit `b8674c86183a5dee38d0c3ede392e189593025e5`). Open the files yourself and give file, symbol, and a one-sentence reading for each. Say what you read and what you ran.

- T1: where are `lora_A` and `lora_B` created, and with which shapes?
- T2: where is `scaling` set, and what changes with `use_rslora`?
- T3: which matrix is zero after `reset_lora_parameters` by default? Name one option that takes another path.
- T4: what does `Linear.forward` add for each active unmerged adapter, and in which order are its operations?
- T5: what does `get_delta_weight` return, and why does it need `fan_in_fan_out`? How do `merge` and `unmerge` use it?
- T6: which targets does a `LoraConfig` without `target_modules` resolve to for qwen2? Where is that written?
- T7: name one difference between your `LoRALinear` and the PEFT layer.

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
