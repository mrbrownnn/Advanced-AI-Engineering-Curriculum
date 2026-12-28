# LAB C — Patch Grids and Position Interpolation

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 1.3, 1.4 and 1.5).

## Situation

A customer wants sharper input, so someone proposes to serve an existing encoder at a larger size and
"just interpolate the positions". Three libraries do this in three ways. You must find out how far the
embeddings move, whether the kernel matters, and what an input that does not divide by the patch size does.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/patches.py`: grid shape, dropped pixels, patchify without a convolution, parameter counts,
the position-table resize with three kernels, and the rule that says what each library does with a given size.

Provided in `../_shared/`, read them: `tiny_vit.py` holds `toy-clip` (one CLS row in the position table) and
`toy-siglip` (no prefix row), both trained at 56 px with patch 8, so 7 x 7 patches. `scenes.py` draws the same
scene at any size. No image is enlarged in this lab, except in one control.

**`transformers`, `timm` and big_vision are not installed and not run.** You use the PyTorch and SciPy calls that the
lesson names, on toy tables. `serve_plan` encodes the lesson's code trace. The top-1 accuracy is that of the toy's own
three heads. It stands in for the zero-shot accuracy of the spec.

## BREAK

`run_resolution.py` also serves three wrong tables: the grid transposed before resizing, the CLS row treated as a
patch, and no positions at all. `run_patchify.py` flattens patches with the channel last. For each, find out whether
anything raises, and which measurement shows it. Then read the 57 and 60 px columns.

There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Patchify equivalence, remainder pixels | exact | the same check on your encoder's patch conv |
| Kernels and antialias flag | the real PyTorch and SciPy calls | the three libraries at pinned versions |
| Cosine to native, per patch and pooled | two toy encoders, 11 sizes | a released ViT-B/16 at 224, 256, 384 and 448 px |
| Zero-shot top-1 | shape, colour and cell heads of the toy | a fixed labelled image set |
| 225 px input | the decision rule, and 57 px on the toy | catch the real error message |

## Run

```bash
cd 01-vision-transformer-encoders/labs/lab-c-position-interpolation
python -m pytest tests -q
python experiments/run_patchify.py     # writes results/<stamp>-patchify/
python experiments/run_resolution.py   # writes results/<stamp>-resolution/, about 12 s
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
