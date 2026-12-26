# LAB A — Memory Ledger and Recompute Boundary

**Hardware**: CPU (optional COLAB extension for measured GPU peaks)
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 26.1-26.2).

## Situation

A team divides 16 bytes per parameter by the number of ranks and says the run fits. It then
runs out of memory. You will build the ledger they should have used, and test it against a
simulated allocation trace. You will also measure what autograd really keeps in a tiny layer,
and repair a checkpointing helper that gives wrong gradients.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/ledger.py`: state bytes per ZeRO stage, padding, activation bytes and replay cost per
   policy, the full peak ledger, a peak snapshot of a trace, and the search for the longest
   sequence that fits. Do this first. The trace generator calls your `shard_elements`.
2. `starter/measure.py`: count the bytes that autograd saves during a real forward pass.

Provided, read them: `config.py` (model, plan, event), `memtrace.py` (the simulated step and a
caching pool; its assumptions are listed at the top), `tiny_layer.py` (a real attention layer).

The big-model numbers are **simulated**. The tiny-layer numbers are real CPU measurements.

## BREAK

1. Planted bug: `starter/bugged_checkpoint.py` is the helper that `tiny_layer.py` uses. It saves
   memory, the loss is right, and training runs. The gradients are wrong in some settings. Find
   out which settings, then why, and fix it in place. `tests/test_break.py` stays red until the
   fix and your `measure.py` are both right.
2. Inflate one wrap group. The experiment puts twelve layers into the first group, or into the
   last. The same bytes are gathered, but the residual differs. Explain that from the trace.
3. Turn on full recomputation, then raise `in_flight` from 1 to 4. How much of the saving is left?
4. Run the boundary experiment again with a 16 GB device. Which predictor gets worse, and which
   ledger term starts to matter?

## Coverage of the spec

| §06 item | Here | Left for a real run |
|---|---|---|
| Sharding stage, wrap groups, length, in-flight microbatches, TP/SP | simulated trace | your framework's memory snapshot |
| FSDP1 and FSDP2 | padding only, as defined in `shard_elements` | hooks, mixed precision, real allocator |
| Checkpoint policy | formulas, plus real saved bytes in one tiny layer | peak on a GPU |
| Peak allocated and reserved | simulated | `max_memory_allocated` and `max_memory_reserved` |
| Replayed FLOPs, collective bytes | arithmetic | time |
| Microbatch size | in the formulas; change `Plan.batch` yourself | your workload |

## Run

```bash
cd 26-distributed-low-precision-training/labs/lab-a-memory-ledger
python -m pytest tests -q
python experiments/run_boundary.py       # 80 GB device; writes results/<stamp>-boundary/
python experiments/run_boundary.py 16    # the same plans on a 16 GB device
python experiments/run_measured.py       # writes results/<stamp>-measured/
```

Optional on Colab: run `TinyLayer` with a larger `h` on the GPU and compare
`torch.cuda.max_memory_allocated()` with your ledger. No notebook is supplied.

## Submit

`report.md`, your `starter/` with the repaired helper, and the `results/` directories you cite.
