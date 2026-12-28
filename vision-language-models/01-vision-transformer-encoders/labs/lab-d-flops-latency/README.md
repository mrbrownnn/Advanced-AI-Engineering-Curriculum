# LAB D — Predicted FLOPs versus Measured Encoder Latency

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 1.6).

## Situation

The capacity plan for an image service was made from a FLOP formula. You must say where that formula predicts
time well, where it does not, and whether it can compare two encoders that emit the same number of tokens.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/cost.py`: the FLOP formula and its split, the crossover point, a timing loop with warm-up and an injected
clock, a robust summary, the growth exponent of time against FLOPs, and a check that all points of a curve were
measured under the same conditions.

Provided, read them: `fixtures/encoders.py` holds a plain ViT and a hierarchical encoder with convolutions at
strides 4, 8 and 16. Both return N tokens of width 192 for the same image. `../_shared/peakmem.py` counts live
tensor bytes.

**The times are real, but they are times of your CPU on one thread, for untrained toy encoders.** They are not
latencies of any released model. The hierarchical encoder is not FastViT. Close other programs before you measure.

## BREAK

The experiment prints all three breaks of the spec:

1. the cold first call, divided by the warm median;
2. a curve whose attention backend switches above N = 576;
3. the same encoder in BF16.

For each, write the wrong conclusion that a careless reader would draw. There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Resolution | 4 to 1936 tokens | your encoder at three sizes |
| Encoder family | plain and hierarchical toys | a ViT and a FastViT-style encoder |
| Attention backend | PyTorch `math` and `fused` on CPU | the kernels of your GPU; log which one ran |
| dtype and batch | FP32, BF16, batch 1 and 4 | the serving dtype and batch size |
| Median, spread, FLOPs, attention share, peak memory | measured or counted | the same, with device synchronization before each clock read |

On a GPU, `time_runs` needs a function that waits for the device. Otherwise you time the launch, not the work.

## Run

```bash
cd 01-vision-transformer-encoders/labs/lab-d-flops-latency
python -m pytest tests -q
python experiments/run_latency.py   # writes results/<stamp>-latency/, about 10 s
```

Run it at least twice, in separate processes. Keep all directories.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
