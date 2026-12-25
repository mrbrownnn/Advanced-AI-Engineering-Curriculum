# LAB B — Fusion and Triton Resource Trade-Off

**Hardware**: CPU (optional COLAB extension)
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 5.2).

## Situation

A service computes `y = silu(x + b)` with two kernels. Someone proposes to fuse them.
The proposal comes with one favorable number. You will write both versions, count the
work each one does, price it with the Lesson 5.2 ledger, and then time a real fused loop
to see whether the ledger was right.

## PREDICT gate

Commit `report.md` sections 1-2 before you run `experiments/run_fusion_sweep.py`.

## What to build

Read `starter/machine.py` first. It is provided: a toy device that runs a grid of program
instances the way a Triton launch does, and counts launches, bytes, and compiles.

1. `starter/kernels.py`: two small kernels, the fused kernel, and the two launch
   wrappers. You compute offsets and masks yourself, for sizes that do not divide
   evenly and for strided buffers.
2. `starter/ledger.py`: the cost ledger, the break-even call count, the unexplained
   remainder, and the rollback rule.

The experiment has two parts. Part 1 prices your counted work with **assumed** device
numbers, so its winners follow from the assumptions. Part 2 **measures** three NumPy
versions on your CPU: eager, preallocated (the strong baseline), and fused blocks.

## BREAK

- Remove the mask from the fused kernel and run n = 65 with block 64. What would a real
  device do instead of raising an error?
- Choose the block size from n, so that each shape gets its own. Count the compiles.
- Find a setting of `DEVICE` or `LIVE_VALUES` where the fused kernel loses even when
  warm. Name the term that did it.
- Give `decide` unpaired timings in a shuffled order. Does the verdict survive?

## Coverage of the spec

| §06 item | Here | Left for real hardware |
|---|---|---|
| Fused kernel, numerical tests, launch count, recompiles | toy machine | GPU extension |
| Block size, width, alignment, stride, cold/warm | experiment part 1 | GPU extension (no stride) |
| Registers, spills, occupancy | assumed numbers in the ledger | generated code and counters |
| Eager and strong baseline | NumPy, part 2 | `torch.compile`, GPU extension |
| Generated-code excerpt or trace | not covered | GPU extension |
| Batch, shared memory, end-to-end time | not covered | your own model |

**GPU extension (optional).** `colab.ipynb` runs `experiments/gpu_triton.py`: a real Triton
kernel against eager, in-place, and `torch.compile`. It was not executed by the author.

## Run

```bash
cd 05-inference-optimization/labs/lab-b-fusion-tradeoff
python -m pytest tests -q
python experiments/run_fusion_sweep.py     # writes results/<stamp>-fusion-sweep/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
