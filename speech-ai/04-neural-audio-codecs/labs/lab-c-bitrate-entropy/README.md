# LAB C — Bitrate Frontier and Entropy Gap

**Hardware**: CPU (optional COLAB extension on a real codec)
**Effort**: 4h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 4.4).

**Needs LAB B**: the experiments import your `quantizers.py`. The tests of this lab do not.

## Situation

Three people quote three numbers for the same codec. The storage team uses the entropy-coded
rate, the vendor uses the nominal rate, and the language model team needs a token budget. You
will compute all of them from one code stream, and find how many levels each kind of content needs.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. Fix your
definition of "saturated" there too. The answer depends on it.

## What to build

`starter/rates.py`:

- the entropy of an index stream, and what a perfectly used codebook would show with the
  same number of observations;
- the cost of an adaptive coder that must learn the frequencies while it sends;
- the four rates of one stream, the saturation level, and DAC's quantizer dropout rule.

Provided, read them: `../_shared/synth.py` (clean speech-like, noisy, and music-like audio),
`../_shared/fit.py` (RVQ codebooks by k-means) and `../_shared/toy_codec.py`.

The codec here is an RVQ over log-mel frames at 100 frames per second. It is a toy. Its
rates and errors are not those of EnCodec or DAC.

## BREAK

`experiments/run_dropout.py` trains without dropout, then decodes with fewer levels than
encoded. Predict the damage first. Then check it against the seed spread. If the damage is
small, explain what this toy decoder lacks.

`run_frontier.py` has a second break: a codec fitted to clean speech only gets noise and music.
Look at the entropy and the distortion together. Is a low entropy good news?

There is no planted bug in this lab. The one for this module is in LAB E.

## Coverage of the spec

| §06 item | Here | Left for a real codec |
|---|---|---|
| Levels, three content types | measured on synthetic audio | your recordings, with consent |
| Codec | two toy RVQs | EnCodec, DAC: decode codes with 1..Q levels |
| Log-mel distance, per-level entropy, rates | measured | same code; pass real code arrays |
| Listening note | not possible | required: write it before you look at the curve |
| Decode without dropout | toy autoencoder | a fine-tune with dropout disabled |

`rate_report` takes any `[frames, levels]` integer array, so it works on real codes as it is.

## Run

```bash
cd 04-neural-audio-codecs/labs/lab-c-bitrate-entropy
python -m pytest tests -q
python experiments/run_frontier.py    # about 5 s; writes results/<stamp>-frontier/
python experiments/run_dropout.py     # about 8 s; writes results/<stamp>-dropout/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
