# LAB E — Serving Parity Harness

**Hardware**: CPU
**Effort**: 2h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 1.7).

## Situation

A team moves preprocessing to a new path and says "the answers did not change". You build the gate
that decides whether the new path may ship. It must name the first stage that differs, judge every image,
and work in the dtype that the encoder is served in.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/harness.py`: the step size of BF16 and FP32, a comparison with `delta_max`, `rho` and steps, the first divergent
stage, limits, the gate over an image set, and a check for features that the image set lacks.

**This lab reuses Lab A.** `fixtures/pipelines.py` calls your `load_rgb` and `normalize`. Finish
`lab-a-pixel-contract/starter/pixels.py` first. Only the last test and the experiment need it. The other tests do not.

Provided, read it: `fixtures/pipelines.py` runs the reference, or a candidate with one of 13 faults, and returns
every stage: pixels, geometry, normalized, patch_embed, tokens, pooled.

**No GPU is used.** The candidate runs on CPU, with the same encoder as the reference. The BF16 rounding is real.
A GPU kernel may round in other places. |Δlogprob| comes from the three heads of the toy encoder, not from a VLM.

## BREAK

1. Read the FP32 table as if it were your only test. Which fault do you ship?
2. Read the column for the easy set. It has no EXIF-rotated images and no `tRNS` images. Which faults do you ship?
3. `missing_features` prints what the easy set lacks. Would you run it before or after the gate?

There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Reference and candidate | CPU pipelines with injected faults | your processor and your GPU path |
| dtype | FP32 and BF16 | the serving dtype on the serving device |
| Faults of Labs A to C | 13; the wrong pad colour is left out, because no toy encoder uses pad | add it for a LLaVA-style encoder |
| Per-stage `delta_max`, `rho`, cosine | measured | the same, with golden tensors saved to disk with versions |
| Mean abs. Δlogprob of a VLM | the toy's own heads | a fixed prompt set on your VLM |

## Run

```bash
cd 01-vision-transformer-encoders/labs/lab-e-parity-harness
python -m pytest tests -q
python experiments/run_parity.py   # writes results/<stamp>-parity/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
