# LAB A — A Versioned WER Harness and Normalizer Sensitivity

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 12.1, 12.2).

## Situation

Your team compares three sizes of one ASR model. Two colleagues report different WERs for
the same transcripts, and both did the arithmetic correctly. They used different text
normalizers. You will build a harness that always names its normalizer, and then find out
when the normalizer matters more than the model.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/normalizers.py`: three normalizers. `whisper_style` follows the eight steps of
   Lesson 12.2 and must reproduce the rows recorded there.
2. `starter/harness.py`: alignment, WER, MER, tokens, `score`, and a paired bootstrap interval.

Start with `align`, then `tokens`, `wer` and `score`. The tests use only the standard
library and NumPy; `jiwer` is not needed.

Provided, read them: `tables.py` holds the word tables and a small number parser.
`corpus.py` generates references and simulated recognisers.

**No real recogniser runs here.** A "model size" is an assumed error rate, and an "output
style" says how a model writes correct words: `verbatim` (lower case, spoken numbers) or
`written` (capital letter, full stop, digits). `whisper_style` is a re-implementation that
matches the recorded rows. It is not the pinned `EnglishTextNormalizer`.

## BREAK

`experiments/run_break.py` feeds three kinds of difficult input to your harness.

1. Strings such as `p m` and `o k`. Explain each WER that is not 0.
2. A Hindi slice in which every error is a wrong vowel sign. Compare the English normalizer
   with raw CER. Look at the number of reference words before and after.
3. Clips without speech, on which a model may invent a phrase. Compare three policies:
   drop the clips, pool their insertions, or report them as a separate slice.

This lab has no planted bug. Labs B and D have one each.

## Coverage of the spec

| §06 item | Here | Left for real models |
|---|---|---|
| H, S, D, I, pooled WER, MER, CER, space rule | exact | the same check against `jiwer` or `sclite` |
| Normalizers `wer_default`, `wer_standardize`, Whisper English | re-implemented | run the pinned `jiwer` and `openai/whisper` commits |
| Model-size comparison with a paired interval | simulated error rates | two adjacent checkpoints on one labelled set of at least 200 utterances |
| `p m` / `o k`, Hindi, empty references | fixed strings and synthetic lists | real Hindi speech and real silent clips |
| Normalizer commit in the report | version string of your code | the commit hash of the package you ran |

## Run

```bash
cd 12-speech-evaluation/labs/lab-a-wer-harness
python -m pytest tests -q
python experiments/run_sensitivity.py     # writes results/<stamp>-sensitivity/
python experiments/run_break.py           # writes results/<stamp>-break/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
