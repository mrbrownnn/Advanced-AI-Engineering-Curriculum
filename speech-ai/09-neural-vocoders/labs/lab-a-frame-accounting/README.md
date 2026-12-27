# LAB A — Frame, Sample and Upsampling Accounting

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 9.1-9.3).

## Situation

A TTS team joins clips end to end and hears the audio drift against the captions. Each clip is
only a few milliseconds off. You will write the arithmetic that says how many frames and samples
each vocoder must return, and then hold it against real PyTorch operators.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/accounting.py`: padding rules, frame count, inverse-STFT length, transposed-convolution
length, a stack checker, and the WaveNet receptive field and mu-law level.

Provided, read them: `configs.py` holds the three configurations. `measure.py` runs `torch.stft`,
`ConvTranspose1d` and `torch.istft` on dummy tensors and returns the lengths.

The hypothesis says output length is hop x frames for every padding rule. Vocos ends in an
inverse STFT, and an inverse STFT must also cut something off its two ends. Think about that
before you predict.

## BREAK

The spec asks for a stack whose product is 240 while the frames were made with hop 256. No single
rate of the pinned stacks can be edited to give 240, because 240/256 = 15/16 needs a rate that is
a multiple of 16. The lab therefore uses a teaching stack with rates 16, 4, 2, 2 and changes 16
to 15.

The experiment sends a tone through two paths:

- **waveform path**: the tone already exists at frame rate and the layers interpolate it;
- **frame-value path**: the frame *says* "220 Hz" and an oscillator at the output rate reads it.

Predict duration and pitch for each path before you look. Then decide which path a mel vocoder is
closer to, and check the sentence in Lesson 9.3 about a hop of 300 against your answer.

## Coverage of the spec

| §06 item | Here | Left for you with the real checkpoints |
|---|---|---|
| Frame count, output samples, end trim | formula and real operators | the same check on each repository's own feature code |
| Per-layer lengths | real `ConvTranspose1d`, dummy weights | hooks on the released generator |
| Vocos head | both trims | read which one the checkpoint's config selects |
| Hop mismatch, pitch and duration | two toy paths | one sentence through a real checkpoint with an edited config |

## Run

```bash
cd 09-neural-vocoders/labs/lab-a-frame-accounting
python -m pytest tests -q
python experiments/run_accounting.py     # writes results/<stamp>-accounting/
```

## Submit

`report.md`, your `starter/accounting.py`, and the `results/` directory you cite.
