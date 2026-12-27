# LAB E — Word Timestamps and Aligner Bias

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 5.7).

## Situation

Customers say that subtitles appear late. The recognizer returns the right words, and the
times come from its CTC head. You will build the aligner, measure the signed error of each
timestamp method, and decide what to ship: another method, a fixed offset, or another model.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/align.py`: forced alignment (Viterbi on the CTC lattice), spans, words, seconds,
greedy spike times, a summary with an interval over utterances, and a fixed offset fitted on dev.

Provided, read them: `../_shared/align_toy.py` (sentences and models), `../_shared/toy_speech.py`
(features and exact word times), `../_shared/ctc_model.py` (encoder and training).
`fixtures/aligners.npz` holds four trained models: plain CTC and CTC trained on with label
priors, at 4x (40 ms frames) and 8x (80 ms). `fixtures/make_aligners.py` made them; you need not run it.

**There is no audio and no human annotation.** Reference times are exact because the
generator placed every letter. Tokens are word pieces, so one token often covers several
letters. The models are trained; nobody told them where to put their spikes.

## BREAK

`run_timestamps.py` ends with three breaks. For each one, find the number that reveals it:

1. one wrong word in the transcript;
2. 80 ms frames converted as if they were 40 ms;
3. a model with the blank as last class, aligned with the default blank 0.

There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for real audio |
|---|---|---|
| Spikes, span edges | toy models, 40 and 80 ms frames | your model's CTC head and torchaudio `forced_align` |
| Third aligner | the same model trained on with label priors | MFA or a published prior-trained aligner |
| Noise condition | feature noise 0.5 and 0.9 | noise and codecs applied to audio |
| Signed error, MAE, word duration, intervals | experiment | a corpus with human word times, for example TIMIT |
| Wrong transcript, frame duration, blank | experiment | the same three checks on your batch job |

## Run

```bash
cd 05-ctc-transducer-asr/labs/lab-e-word-timestamps
python -m pytest tests -q
python experiments/run_timestamps.py    # writes results/<stamp>-timestamps/
```

`span edges` is scored on the utterances where the greedy text is right, so that it can be
compared with `spikes`. `span edges, all` uses every utterance. The arrow in the MAE columns
shows the error before and after the dev offset.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
