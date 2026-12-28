# LAB B — Geometry Policies on Screenshots and Photos

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 1.2).

## Situation

Users upload phone screenshots, wide screenshots, long receipts and photos. The encoder
wants 336 x 336. You must say what crop, pad and squash each remove, shrink or distort, first
with arithmetic and then by measurement, and which small text is still there afterwards.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/geometry.py`: scale factors, kept fraction, the kept box in the source, the content box
in the encoder input, the map from a source point to an encoder point, glyph height in patches,
distortion, and the period of the false pattern that an unfiltered resize creates.

Provided, read them: `../_shared/geometry_ops.py` and `resample.py` do the real resizing.
`fixtures/text_probe.py` draws lines of random bitmaps and holds a small trained probe that
answers "is there text?". For each line there is a flat bar with the same size and average ink.
A probe that only looks for dark regions would call the bar text.

**The pages are drawn, the glyphs are random bitmaps, and the probe is one patch projection with
a small MLP.** Its limits are not the limits of a real encoder.

## BREAK

`run_breaks.py` does four things:

1. checks your boxes with edges drawn on tall images;
2. resizes stripes at 6x with and without the antialias filter;
3. does the same with text, and compares the resize backends;
4. feeds `toy-clip` a black pad colour, a crop shifted by one pixel, an unfiltered resize, and a squash.

For each, write down first what you expect. There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Kept fraction, glyph size in patches | exact, tested against real resizes | your own upload sizes |
| Policy and aspect ratio | four page sizes, three policies | 20 of your images, and the crop box drawn on them |
| Backend and antialias flag | PyTorch and a port of the 8-bit method | installed Pillow and torchvision, OpenCV |
| Text-presence probe | a trained toy probe | a zero-shot or captioning model |

## Run

```bash
cd 01-vision-transformer-encoders/labs/lab-b-geometry-policies
python -m pytest tests -q
python experiments/run_policies.py   # writes results/<stamp>-policies/, about 25 s
python experiments/run_breaks.py     # writes results/<stamp>-breaks/, about 12 s
```

`python fixtures/text_probe.py` retrains the probe in about a minute. You do not need it.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
