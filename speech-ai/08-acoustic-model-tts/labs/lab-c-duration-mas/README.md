# LAB C — Duration Control and MAS by Hand and in Code

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 8.3-8.5).

## Situation

Three models predict durations and turn them into frames with three different rounding rules. A
product manager asks for speech "20% slower". What does each rule deliver, and does any symbol
vanish? Then you will look at where duration targets come from: the alignment search, and a batched
version of it that a training loop already uses.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/lengths.py`: the FastSpeech 2, VITS, and Matcha rules, the achieved length ratio, and the
   share of symbols with zero frames. Check them by hand against Lessons 8.3 and 8.5.
2. `starter/mas.py`: the Gaussian log-likelihood matrix, the alignment search, and the score of a path.

The arithmetic of the rules is exact. The predicted durations are synthetic, and the share of very
short symbols (`SHORT_SHARE`) is an assumption that drives the zero-frame counts. In the second
experiment the feature sequences are generated, so the true durations are known. They take the place
of a forced aligner.

## BREAK

1. Very fast control (0.5) and a one-symbol word. Which rules lose symbols?
2. Untranscribed laughter and a missing word. Where do the extra frames go? Does a filler symbol help?
3. Planted bug: `starter/bugged_aligner.py` aligns a whole batch at once. It runs, and its log line
   looks normal. Some of its durations are wrong. Get your `mas` right first, because the tests compare
   with it. Find the fault by measuring, then fix it in place. `tests/test_break.py` stays red until
   you do. Run `experiments/run_mas.py` before and after the fix.

## Coverage of the spec

| §06 item | Here | Left for real checkpoints |
|---|---|---|
| Model and length control value | three rules, eight values | the same rules on predictions from pinned checkpoints |
| Per-symbol durations, zero-frame count, achieved ratio | experiment | compare with `mel_len` or `y_lengths` |
| MAS vs MFA durations | MAS vs known synthetic durations | export `attn` from VITS or Matcha, run MFA on the same audio |
| Laughter | synthetic noise segment | recordings that you may use |
| VITS noise scales (§10) | not covered | sweep on a pinned VITS checkpoint |

## Run

```bash
cd 08-acoustic-model-tts/labs/lab-c-duration-mas
python -m pytest tests -q
python experiments/run_control.py     # writes results/<stamp>-control/
python experiments/run_mas.py         # writes results/<stamp>-mas/
```

## Submit

`report.md`, `starter/` with the repaired aligner, and the `results/` directories you cite.
