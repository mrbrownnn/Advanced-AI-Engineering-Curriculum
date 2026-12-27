# LAB B — VQ, RVQ, and FSQ from Scratch

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 4.2, 4.3, 4.5). Uses CPU `torch`.

## Situation

A team trains a codec. The loss goes down, so everybody is happy. Nobody checks whether the
codebooks are used, or whether the later levels train the encoder at all. You will build
the quantizers and measure both.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/quantizers.py`, in this order:

1. VQ: lookup, straight-through estimator, usage statistics, and the EMA update with
   dead-code replacement.
2. RVQ: encode, decode with fewer levels, and the training pass with and without the detach.
3. FSQ: digits, quantized values with their gradient, and the mixed-radix index.

LABs C, D and E import this file, so finish it first.

Provided, read them: `../_shared/synth.py` makes the audio (vowel-like tones from seeded
parameters). `../_shared/toy_codec.py` is the autoencoder over log-mel frames. It trains
with your functions. It has no waveform decoder.

## BREAK

The experiment runs these recipes. Explain each one.

1. Subtract the level output without the detach. Which numbers change, and which look fine?
2. Turn dead-code replacement off.
3. Compare codes in the full 32-dimensional latent rather than in 4 dimensions. DAC reports
   that a small lookup dimension helps usage. Do you see that here?
4. Start one codebook far from the data, with and without replacement.

There is no planted bug in this lab. The one for this module is in LAB E.

## Coverage of the spec

| §06 item | Here | Left for a real codec |
|---|---|---|
| VQ (gradient, EMA), RVQ, FSQ | built and trained | the same on waveform latents |
| Levels, codebook size, lookup dimension | recipes | DAC also L2-normalises, and projects per level |
| Dead-code threshold | on and off | sweep `Recipe.dead_below` yourself |
| Detach fix | on and off | print `r1.grad_fn` in your training loop |
| Usage, gradient norms, error by level | held-out frames, two seeds | hours of audio, per language and channel |
| Quality | log-mel error in dB | waveform losses and listening |

## Run

```bash
cd 04-neural-audio-codecs/labs/lab-b-vq-rvq-fsq
python -m pytest tests -q
python experiments/run_recipes.py     # trains 24 small codecs, about 15 s; writes results/<stamp>-recipes/
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
