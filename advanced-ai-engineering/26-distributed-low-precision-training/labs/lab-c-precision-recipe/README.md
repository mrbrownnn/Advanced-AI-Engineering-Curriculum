# LAB C — Low-Precision Recipe Breaker

**Hardware**: CPU (optional COLAB extension where FP8 operations are supported)
**Effort**: 3.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 26.5).

## Situation

Someone reports "we train in FP8 and the loss is fine". That names a format, not a recipe, and
does not say how long the run was. You will emulate the small formats in software, build four
scale policies, and find the conditions that break each one. Then you will train a tiny network
with each recipe, and decide which recipes to reject.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. Section 2 must hold
your rejection boundary as numbers. The defaults are `LOSS_GAP` and `ZEROED` in
`experiments/run_training.py`. If you want others, write them in the report first.

## What to build

1. `starter/formats.py`: `quantize` for any small format, with nearest and stochastic rounding,
   and a low-precision accumulator.
2. `starter/scaling.py`: current, delayed, and block scales, a two-level scale, the Hadamard
   matrix, and two warning signals (saturated share and zeroed share).

Provided, read it: `recipes.py` holds the recipes as data and a small NumPy training loop.

What is real here: the rounding, and the training of a tiny network. What is not: this is
**software emulation**. It shows no device's kernels, speed, or operator support. "MX-like" and
"NVFP4-inspired" recipes copy the scale structure named in Lesson 26.5, not a vendor's recipe.

## BREAK

1. Late outlier: read the "late outlier" rows of `run_tensors.py`. How many steps does one bad
   value damage under a delayed scale with history 16, and under a current scale?
2. Transpose: the script quantizes `x.T`, and also transposes the quantized `x`. Explain the difference.
3. Accumulator: 10,000 additions of 0.01 should give 100. Explain each wrong total.
4. Islands: compare the arms that remove one high-precision island. Which one mattered, and which
   one did not? Say why, for this network only.
5. Long horizon: judge every recipe from the first 800 steps under drift. Then look at step 1600.

This lab has no planted bug. The recipes themselves are what you break.

## Coverage of the spec

| §06 item | Here | Left for real hardware or models |
|---|---|---|
| Format, scale timing, history, block, axis, rounding | emulated | supported FP8 kernels |
| Accumulation, islands, outlier transform | emulated | operator coverage of your framework |
| Saturation, zeros, error, scale lag | measured on synthetic tensors | traces from a real run |
| Loss delta against BF16 | tiny network | your model at length |
| Reduction cost | flag: does the scale need the whole current tensor? | measured time |
| Runtime | not covered | needs supported hardware |

The drift is **assumed**: one useless input feature grows exponentially, and its weights are held
at zero. So BF16 cannot be hurt by it. Which recipes fail, when, and what warns first is the result.

## Run

```bash
cd 26-distributed-low-precision-training/labs/lab-c-precision-recipe
python -m pytest tests -q
python experiments/run_tensors.py     # policies on normal, heavy-tail, drifting, and outlier tensors
python experiments/run_training.py    # recipes in a tiny training run, up to 30 seconds
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
