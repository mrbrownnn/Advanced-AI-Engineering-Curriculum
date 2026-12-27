# LAB B — Temporal Artifact Localization

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson GM7.3, Incident GM7.1).
Only NumPy is needed.

## Situation

Users report a brightness pulse, a vertical seam, and colours that change over a long clip.
Three teams each blame another team's stage. You will compute where each stage has its
boundaries, measure flicker and drift, and name the guilty stage by switching the others
off. Then you will check a "fixed" decoder that a colleague wants to ship.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/measure.py`, top to bottom:

1. boundaries of extension calls, decode chunks, and tiles, computed from the settings;
2. the curves: frame difference on static pixels, column difference of the error, and the
   spike ratio;
3. drift: level per call, `b` and `sigma`, and the test for linear growth;
4. `localize(job)`: the set of guilty stages. The three limits are given in the file.

Provided, read both first: `pipeline.py` has the clips, the simulated denoiser with
extension, and every switch you need (`Job`). `toy_vae.py` has the autoencoder.

**Everything here is a simulation.** The clips are a square moving over a blocky background.
The autoencoder has one built-in cause for seams, a normalisation mean taken per piece, so
its spikes can only sit on boundaries. What you can still get wrong, and learn, is where
the boundaries are, when a boundary shows no spike, and which stage a shared one belongs to.

## BREAK

1. Run 12 and 25 calls with `fo = 1` and compare the three conditioning paths in
   `run_extension.py`. Does each path drift linearly, as the hypothesis says? The table fits
   `b` and `sigma` on the first 12 calls and extrapolates to 25. (The growth ratio means
   nothing where the mean drift is near zero.)
2. Turn on `blend`. What happens to the spikes, and what happens to the drift?
3. Planted bug: `starter/bugged_stream.py` decodes in a stream, so memory stays small. The
   brightness pulse is gone, the static background is perfect, and the frame count is right.
   A user still says that motion hitches once and that sound is slightly early. Measure the
   moving part of the picture, find the cause, and fix it in place. `tests/test_break.py`
   stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Tiling on/off, decode chunk size | `run_decode.py`, toy autoencoder | encode and decode a real clip with a video VAE |
| Overlap, number of calls | `run_extension.py`, simulated denoiser | extend a clip with a small open model |
| Static-region difference, spike ratio, drift per boundary | your `measure.py`, works on any `(F, H, W)` array | the same functions on real frames |
| Lossy re-encode bias | 8-bit truncation; a loss of contrast | your own conditioning path |
| Mean colour or subject embedding | mean brightness only | colour channels, a subject embedding |
| Wall time | toy decode time per setting | real decode time against peak memory |

## Run

```bash
cd 07-video-generation/labs/lab-b-temporal-artifacts
python -m pytest tests -q
python experiments/run_decode.py        # about 1 s
python experiments/run_extension.py     # about 10 s
```

## Submit

`report.md`, your `starter/` with the repaired decoder, the boundary-aligned curves, and the
`results/` directories you cite.
