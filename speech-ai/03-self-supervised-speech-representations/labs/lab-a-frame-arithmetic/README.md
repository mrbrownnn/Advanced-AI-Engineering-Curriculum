# LAB A — Frame Arithmetic and Config Audit

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 3.2).

## Situation

A team rebuilt an encoder from its documentation. Whole-second test clips give the right
number of frames, so the config passed review. Word timestamps are late on long clips, and
the streaming service does not agree with the offline service. You will derive every frame
count, receptive field and timestamp from the config, and use them to find what is wrong.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/frontend.py`: frame counts layer by layer, receptive field and jump, the closed
form, sample ranges, centre times, the drift of a rounded frame rate, and an audit that
compares two kernel lists over many lengths.

Provided, read them:

- `../_shared/convstack.py`: a real PyTorch convolution stack with random weights. It is the
  judge for your counts and sample ranges.
- `fixtures/configs.json`: three synthetic configs. Two have the kernels of the pinned code,
  one has the kernels of the docstring in Lesson 3.2.

## BREAK

1. Feed chunks shorter than 400 samples. How many frames come out? What must a service do with that audio?
2. Convert frame indices at 1/49 s per frame and measure the drift at the end of a 60 s clip.
3. Planted bug: `starter/bugged_stream.py` turns audio chunks into frames. It runs, and its
   timestamps look regular. It does not equal the offline encoder. Finish `frontend.py`
   first, because the wrapper uses it. Then measure: count frames, count samples, and compare
   features for several chunk sizes. Fix it in place. `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for real checkpoints |
|---|---|---|
| Closed form against the library | against a real convolution stack | call `_get_feat_extract_output_lengths(n)` on three checkpoints |
| Kernel list, code against docstring | every length from 400 to 47,999 | read `config.conv_kernel` from each loaded checkpoint |
| Receptive field, frame centres | exact, checked with gradients | same arithmetic |
| Drift at 1/49 s per frame | exact | word boundaries of a clip you may use |
| Sub-400-sample chunks | tests and streaming sweep | your serving stack |

The closed form follows from the definition of an unpadded convolution, so a mismatch means
an error in code or config, not a surprising fact about speech.

## Run

```bash
cd 03-self-supervised-speech-representations/labs/lab-a-frame-arithmetic
python -m pytest tests -q
python experiments/run_frame_audit.py     # writes results/<stamp>-frame-audit/
```

## Submit

`report.md`, your `starter/` with the repaired wrapper, and the `results/` directory you cite.
