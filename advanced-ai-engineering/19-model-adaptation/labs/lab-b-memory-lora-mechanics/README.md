# LAB B — Memory and LoRA Mechanics

**Hardware**: CPU
**Effort**: 3.5h, plus 2h for the source trace

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 19.2-19.3).

**Do this lab first.** Labs A and D import your `lora.py`.

## Situation

Your team wants to fine-tune, and two questions block the plan. Will the run fit in memory?
And does your LoRA layer do exactly what the formula says, before and after a merge? You
will answer the first with a prediction and an inventory of real tensors. You will answer
the second by writing the layer and checking it against numbers worked by hand.

The model is a toy decoder with 102,528 parameters (`../_shared/toylm.py`). It is trained
for real, with real gradients, on synthetic tasks (`../_shared/toyworld.py`).

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/lora.py`: the scaling rule, the `LoRALinear` layer, merge and unmerge, and
   `apply_lora`, which freezes a model and wraps the target layers.
2. `starter/memory.py`: predicted bytes for full, LoRA, and QLoRA training, parameter and
   FLOP counts, and an inventory of the tensors that really exist.

Provided, read it: `starter/lowbit.py` has a 4-bit linear layer and a peak-memory meter.
The 4-bit format is a simple uniform one. It is **not** NF4.

Start with `lora_scaling`, then `forward` (one test is a two-by-two example you can check on
paper), then `merge`. Run `tests/test_lora.py` after each step.

## BREAK

`experiments/run_mechanics.py` runs the three breaks of the spec.

1. It raises `r` from 4 to 16 and keeps `alpha` = 8. Find what else changed.
2. It trains `q_proj` and `v_proj` only against all linear layers, at 8,704 parameters each.
3. It merges an adapter trained on the 4-bit base into the fp32 and bf16 bases.

Then make one break of your own: call `inventory` before the first `optimizer.step()` and
compare it with the prediction. Which error would you have reported?

There is no planted bug in this lab. Lab C has the one for this module.

## Coverage of the spec

| §06 item | Here | Left for you on a real model and GPU |
|---|---|---|
| State bytes by dtype, trainable parameters | measured on the toy model | the same inventory on a model of up to 3B parameters |
| Peak, sequence length, checkpointing | live CPU tensor bytes | `max_memory_allocated()` |
| Reserved memory | not possible: no caching allocator here | `memory_reserved()` |
| Step time | printed; depends on this machine | measured with device synchronization |
| QLoRA | uniform 4-bit blocks | NF4, double quantization, paged optimizer |
| LoRA from scratch, merge parity | complete | parity on your model's dtypes |
| Parity with PEFT | see below | required for the rubric |
| Source trace | questions T1-T7 in `report.md` | read at the pinned commit |

**PEFT parity.** `peft` is not a dependency of this repository. In your own environment or a
Colab CPU session, install it, wrap `toylm.load_base()` with
`LoraConfig(r=4, lora_alpha=8, target_modules=[...])`, and copy `lora_A` and `lora_B` of
every layer into your own wrapped model. Set `lora_B` to random values first, or the test
passes for any A. Compare logits unmerged and merged, and write down the PEFT version. The
author has not executed this step.

## Run

```bash
cd 19-model-adaptation/labs/lab-b-memory-lora-mechanics
python -m pytest tests -q
python experiments/run_memory.py        # writes results/<stamp>-memory/
python experiments/run_mechanics.py     # writes results/<stamp>-mechanics/ (about 15 s)
```

## Submit

`report.md` with the source trace, your `starter/`, and the `results/` directories you cite.
