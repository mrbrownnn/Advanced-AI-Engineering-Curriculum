# LAB A — Window, Token, and Language Audit

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 6.1-6.3).

## Situation

Your team replaces an 80-bin, 99-language checkpoint with a 128-bin, 100-language one. The
code around the model has a cached feature step, a few token ids written as numbers, and
one language decision per file. None of these must raise an error to be wrong. You will
write the audit that catches them.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/geometry.py`: pad or trim, the window plan with padding, and a feature check
   that refuses the wrong shape.
2. `starter/tokens.py`: every special id derived from the number of languages, the prefix
   with its prompt budget, and a parser for timestamped output.
3. `starter/language.py`: the masked first step, the language mass before the mask, and
   three language policies.

Provided, read it: `toy_checkpoint.py`. It makes vowel audio, computes real log-mel
features, and trains a small linear recognizer in about a second. The recognizer is **not
Whisper**. Its first step returns logits over a full-size vocabulary, so your code meets the
same ids as with a real checkpoint. `en` is a label, not English speech.

## BREAK

1. Feed 80-bin features to the 128-bin model. First as they are. Then "repaired" by padding
   or stretching to 128 rows. Compare what each failure tells you.
2. Pass `timestamp_begin=50364` to your parser on output of the 100-language checkpoint.
   How large is the error, and which check from Lesson 6.2 finds it at load time?
3. Put 30 s of silence before the speech and detect the language once.

## Coverage of the spec

| §06 item | Here | Left for real checkpoints |
|---|---|---|
| Mel shape, positions, padding for four clip lengths | exact | print the mel tensor just before the encoder |
| Prefix ids, `timestamp_begin`, both language counts | exact, derived | compare with the loaded tokenizer and `model.dims` |
| Language per window, detect-once and forced | toy recognizer | real bilingual files, probability per window |
| WER per window | toy words | real transcripts; the output under a wrong language token may be translation, transliteration or deletion |
| 80-bin features in a 128-bin model | toy recognizer | the same test on your feature cache |

On a real checkpoint: load both, print `model.dims`, build your `TokenTable` from the
tokenizer's language count, assert that it equals the tokenizer's own ids, then repeat the
language table on files you are allowed to use.

## Run

```bash
cd 06-encoder-decoder-asr/labs/lab-a-window-token-audit
python -m pytest tests -q
python experiments/run_ids.py          # writes results/<stamp>-ids/
python experiments/run_language.py     # writes results/<stamp>-language/, a few seconds
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
