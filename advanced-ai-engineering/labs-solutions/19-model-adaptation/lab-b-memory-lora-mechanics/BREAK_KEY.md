# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab (see Lab C).
Numbers are from the reference run on a CPU with torch 2.16, toy model, synthetic tasks.

## Memory

| Method | Predicted state bytes | Measured | Before step 1 |
|---|---:|---:|---:|
| full, pure fp32 | 1,640,448 | 1,640,556 (+0.01%) | -75% |
| LoRA r=4, bf16 base | 344,320 | 344,432 (+0.03%) | -30% |
| QLoRA r=4, 4-bit blocks | 226,560 | 226,672 (+0.05%) | -46% |

**Hypothesis (state bytes within 10%): held.** This is close to true by construction, since
the formula lists the tensors that the program makes. The remainder is Adam's 4-byte step
counter per tensor. The useful failure is the last column: an inventory before the first
step misses both the moments and the gradients.

- The full run uses pure fp32: 4 + 4 + 8 = 16 bytes. The ZeRO layout is also 16, as
  2 + 2 + 12. Equal totals do not mean equal layouts.
- QLoRA prediction: 81,920 / 2 = 40,960 for the blocks, 5,120 for scales, 41,216 for the
  20,608 parameters kept in 16 bits, and 139,264 for the adapter.

Activations plus workspace, bytes:

| | T=16 | T=16 ckpt | T=64 | T=64 ckpt |
|---|---:|---:|---:|---:|
| full | 1,302,920 | 726,024 | 5,247,368 | 2,904,072 |
| LoRA and QLoRA | 1,131,912 | 622,600 | 4,563,336 | 2,490,376 |

LoRA cuts states by 79% and this column by 13%. Gradients must still flow through every
layer to reach the adapters. bf16 does not halve the column here, because the adapter path
casts to fp32 and the loss is computed in fp32.

LoRA steps were slower than full fp32 steps on this CPU (about 33 ms against 4 ms at T=64).
Possible causes are slow bf16 kernels and casts. It was not profiled. Do not carry it over
to a GPU.

## Mechanics (500 records, 4 epochs, lr 3e-3, 300 held-out records)

| Setting | s | Parameters | Update norm, mean | Accuracy, seeds 0 / 1 / 2 |
|---|---:|---:|---:|---|
| all, r=4, alpha=8 | 2 | 8,704 | 8.49 | 0.327 / 0.194 / 0.276 |
| all, r=16, alpha=8 | 0.5 | 34,816 | 6.32 | 0.219 / 0.495 / 0.148 |
| all, r=16, alpha=32 | 2 | 34,816 | 10.47 | 0.689 / 0.995 / 0.770 |
| all, r=16, alpha=8, rsLoRA | 2 | 34,816 | 10.47 | the same run: 8/sqrt(16) = 2 |
| q,v, r=17, alpha=34 | 2 | 8,704 | 8.18 | 0 / 0 / 0 |

- Rank x4 at fixed alpha looks like "rank does not help". At the same scale it helps a lot.
  Three seeds spread widely, so the first two rows cannot be ordered.
- Attention-only LoRA fails at this budget. With more epochs it does learn part of the task,
  so this is speed at a fixed budget, not proof that it lacks the capacity.
- These are results on one toy task and one learning rate. They agree in direction with
  CLM-015 but do not test it.

## Merge

| Trained on | Merged into | Max logit error | Argmax changed | Held-out accuracy |
|---|---|---:|---:|---|
| fp32 | fp32 | 1.5e-5 | 0.00% | 0.327 -> 0.327 |
| fp32 | bf16 | 0.17 | 0.26% | 0.327 -> 0.332 |
| 4-bit | fp32 | 5.7 | 11.0% | 0.255 -> 0.260 |
| 4-bit | bf16 | 5.7 | 11.0% | 0.255 -> 0.265 |

**Hypothesis (fp32 merge parity): held** at a tolerance of 1e-4 on logits. The 4-bit rows are
not an arithmetic error: merging into fp32 gives the same drift. The adapter was trained
around the 4-bit weights, and the merge replaces those weights with others. Accuracy did not
fall here, although 11% of next-token choices moved. Accuracy alone would have missed it.

## Source trace: expected answers

Limited to what Lesson 19.3 states. Verify anything else at the pinned commit.

- T1: `src/peft/tuners/lora/layer.py::LoraLayer.update_layer`; `lora_A = nn.Linear(in_features, r)`,
  `lora_B = nn.Linear(r, out_features)`.
- T2: the same function; `lora_alpha / r`, or `lora_alpha / math.sqrt(r)` with `use_rslora`.
- T3: `lora_B` is zero and `lora_A` is Kaiming-uniform. PiSSA, OLoRA, and LoftQ take other paths.
- T4: `lora_B(lora_A(dropout(x))) * scaling`. Variants such as DoRA use their own forward.
- T5: `transpose(B @ A, fan_in_fan_out) * scaling`. `merge` adds it, with an optional
  NaN-checked `safe_merge`; `unmerge` subtracts it. Which layers store a transposed weight:
  verify at the pinned commit.
- T6: `["q_proj", "v_proj"]`, from
  `src/peft/utils/constants.py::TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING`.
- T7: for example no dropout, one adapter per layer, no `safe_merge`, no DoRA.
