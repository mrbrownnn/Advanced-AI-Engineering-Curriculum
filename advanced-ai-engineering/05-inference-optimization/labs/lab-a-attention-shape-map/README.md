# LAB A — Attention Parity and Shape-Regime Map

**Hardware**: CPU (optional COLAB extension)
**Effort**: 4h (the §09 source trace is separate)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 5.1).

## Situation

You have a trusted attention function. It writes the full score and probability
matrices to slow memory. A tiled version promises the same answer with less traffic.
You will write the tiled version, prove that it computes the same thing, and map the
shapes where the promise holds and where it does not.

## PREDICT gate

Commit `report.md` sections 1-2 before you run `experiments/run_shape_map.py`.

## What to build

Read `starter/reference.py` first. It is provided: the trusted path, the mask rules,
the GQA head map, and `Meter`, which counts slow-memory bytes.
Then write `starter/tiled_attention.py`, in this order:

1. `init_state`, `update`, `finalize`: the online softmax state. Check them against the
   Lesson 5.1 worked example by hand before you run the tests.
2. `largest_square_tile`: how big a tile fits on chip.
3. `tiled_attention`: the loops, with masks, GQA, and ragged batches.
4. `dense_traffic_bytes`: the prediction for section 1 of your report.

The experiment prints two ratios per shape. **Traffic** is a byte-count model.
**NumPy time** is a real measurement of Python and NumPy on your CPU. The second does
not tell you how a GPU attention kernel behaves.

## BREAK

- Start `m` at 0, then leave out the rescale factor, then ignore the mask. Note which
  test catches each one, and whether the output still looked reasonable.
- Find a shape where tiling moves *more* bytes than the reference. Explain it with the formula.
- Raise the scale of the queries until float32 outputs of the two paths differ more than your tolerance.

## Coverage of the spec

| §06 item | Here | Left for real hardware |
|---|---|---|
| Correctness, NaN/Inf, extreme logits, causal mask, GQA, ragged batch | tests and experiment | dtype fp16/bf16, local (sliding-window) mask |
| Traffic | byte-count model | hardware counters, achieved bandwidth |
| Cold and warm time, peak memory | NumPy time only | GPU extension |
| Attention share | toy attention + MLP | a real model |
| Fallback | tile does not fit | the real backend's dispatch rules |
| Profiler traces for three regimes | not covered | GPU extension |
| §09 source trace | not covered | attach yours |

**GPU extension (optional).** `colab.ipynb` runs `experiments/gpu_sdpa_map.py`: PyTorch's
math, memory-efficient, and flash backends over a shape map, with peak memory and
profiler traces. It was not executed by the author.

## Run

```bash
cd 05-inference-optimization/labs/lab-a-attention-shape-map
python -m pytest tests -q
python experiments/run_shape_map.py     # writes results/<stamp>-shape-map/
```

## Submit

`report.md`, your `starter/`, the `results/` directories you cite, and your source trace.
