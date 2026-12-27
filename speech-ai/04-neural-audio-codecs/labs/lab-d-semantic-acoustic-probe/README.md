# LAB D — Semantic versus Acoustic Level Probe

**Hardware**: CPU (optional COLAB extension on real codecs)
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 4.6).

**Needs LAB B**: the experiment imports your `quantizers.py`. The tests of this lab do not.

## Situation

A colleague says: "Level 1 of our codec is semantic. A probe reads phones from it far better
than from level 4." You will build that probe, add what is missing (a floor, an honest
split, the right interval), and decide whether the sentence follows.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/probe.py`: one-hot features, one row per utterance for the speaker probe, a split by
group, a linear probe, the shuffled floor, and a paired bootstrap that resamples groups.

Provided, read them:

- `../_shared/semantic_codecs.py`: three toy codecs with the same bits per frame. `acoustic` is a
  plain RVQ. `distilled` puts a semantic level first in one residual stack. `split` runs the
  semantic level in parallel.
- `../_shared/synth.py`: eight vowel-like phones. A "speaker" is a set of parameters.

**This is a simulation.** The teacher is a stand-in for HuBERT or WavLM features. It uses no
phone labels, but it removes the utterance mean, and with it much of the speaker. Read its
docstring before you interpret anything.

## BREAK

1. Run the same probe on the acoustic codec's level 1. The experiment does. What is left of
   the colleague's sentence?
2. Shuffled codes give the floor. Is it equal to 1/8? Why might it differ?
3. Compare the interval by frame with the interval by speaker.

There is no planted bug in this lab. The one for this module is in LAB E.

## Coverage of the spec

| §06 item | Here | Left for real codecs |
|---|---|---|
| Codec, level, levels used | three toy codecs | EnCodec, and SpeechTokenizer or Mimi, with pinned SHAs |
| Phone probe per level | measured on toy codes | phone labels from a forced aligner |
| WER of resynthesis | phone error of a linear recogniser | WER of an ASR model on decoded audio |
| Speaker-embedding cosine | cosine of the mean log-mel | a speaker-verification model |
| Paired intervals | by held-out speaker | the same function, with many more speakers |
| Listening panel note | not possible | required |

`probe.py` takes plain arrays, so it works on real codes as it is. Hypothesis CLM-026 is about
real checkpoints. This lab cannot settle it.

## Run

```bash
cd 04-neural-audio-codecs/labs/lab-d-semantic-acoustic-probe
python -m pytest tests -q
python experiments/run_probe.py     # about 5 s; writes results/<stamp>-probe/
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
