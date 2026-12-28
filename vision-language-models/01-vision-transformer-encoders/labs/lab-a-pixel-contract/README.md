# LAB A — Reproduce and Break the Pixel Contract

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 1.1 and 1.7).

## Situation

You own the image loader of a vision service. Two encoders sit behind it, and each was
trained on its own version of "the pixels". First you build a loader that reproduces the
reference tensors within a tolerance fixed in advance. Then you break one field at a time
and find out which instrument sees which fault: channel statistics, a range check,
a tensor diff, or the embedding.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/pixels.py`: EXIF orientation, alpha and `tRNS` compositing, normalization, the whole
pipeline, the allowed value range, channel statistics, and the tensor diff.

Provided in `../_shared/`, read them:

- `scenes.py`: drawn images. An `Upload` holds stored pixels and the metadata a decoder reports.
- `resample.py`: an 8-bit two-pass bicubic resize and PyTorch's float version.
- `geometry_ops.py`: crop, squash and pad.
- `tiny_vit.py`: two tiny encoders, `toy-clip` and `toy-siglip`, with frozen weights.

`fixtures/golden.npz` holds the correct 8-bit images before normalization. The instructor's
reference made them. They stand in for a pinned processor. The tolerance is 1e-5.

**No file is decoded, no photograph is used, and Pillow and `transformers` are not needed.**
The encoders are toys. Cosines describe them, not CLIP or SigLIP.

## BREAK

1. Planted bug: `starter/bugged_levels.py` compares two 8-bit images against torchvision's
   published test bounds. It runs and prints believable numbers. Something in it is wrong.
   Run `run_resize_backends.py` and compare its level columns with the tensor column, which
   comes from your own `tensor_diff`. Find the cause by measuring and fix it in place.
   `tests/test_break.py` stays red until you do. It does not use your `pixels.py`.
2. `run_faults.py` injects eight faults: normalized twice, no `/255`, the other encoder's
   constants, BGR, EXIF ignored, `tRNS` ignored, alpha over black, another resize backend.
   For each fault, name the cheapest instrument that sees it.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Match two processors within a tolerance | golden arrays of two toy contracts | `CLIPImageProcessor` and `SiglipImageProcessor` at pinned versions |
| EXIF, alpha, channel order, constants, count | exact, on synthetic uploads | decoding real JPEG and PNG files with Pillow |
| Resize backend | PyTorch's kernel against a NumPy port of the 8-bit method | the installed Pillow and torchvision |
| Pooled and per-patch cosine | toy encoders | a released CLIP and SigLIP image encoder |

For the real run: save the processor's tensors for 20 of your own images, record the package
versions, then reuse `tensor_diff` and `compare_levels` unchanged.

## Run

```bash
cd 01-vision-transformer-encoders/labs/lab-a-pixel-contract
python -m pytest tests -q
python experiments/run_resize_backends.py   # writes results/<stamp>-resize-backends/
python experiments/run_faults.py            # writes results/<stamp>-faults/
```

Run the backend comparison once before and once after the repair. Keep both directories.

## Submit

`report.md`, your `starter/` with the repaired comparison, and the `results/` directories you cite.
