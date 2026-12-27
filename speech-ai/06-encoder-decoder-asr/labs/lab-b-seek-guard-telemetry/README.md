# LAB B — Long-Form Seek and Guard Telemetry

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 6.5-6.6, Incident 06.1).

## Situation

A customer complains about "thank you" in the middle of silence. Overall WER is fine. To
find the cause you need one log row per window: where it started, what the guards saw, and
what the loop did. You will write the guards, the seek rule and the attribution, and then
audit a loop that a colleague wrote around them.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/guards.py`: compression ratio, average log-probability, and three decisions.
2. `starter/seek.py`: cut a window's tokens into segments and compute the seek advance.
3. `starter/attribution.py`: silent-region insertions, recovered words, words lost in a
   skipped span, and insertions per window by no-speech probability.

Provided, read it: `toy_longform.py`. It simulates timelines, a VAD score per span, and a
decoder that returns tokens, log-probabilities and a no-speech probability. **It hears no
audio.** Its error rates are the numbers in `Assume`, and they are invented. So this lab
can show what the control loop does with given signals. It cannot show how often Whisper
produces them.

## BREAK

1. Planted bug: `starter/bugged_transcribe.py` runs and gives normal-looking transcripts.
   The default rates seldom reach high temperatures, so also run it with
   `Assume(loop_beam=0.95)`. Read consecutive log rows and compare each decision with
   Lessons 6.5 and 6.6. Fix it in place. `tests/test_break.py` stays red until you do.
   Fix it before you trust the experiments.
2. Every timeline already has 60 s of room tone and 30 s of music spliced in. Pass
   `splice=False` to `make_recording` to see what they add.
3. `run_ablation.py` replays the Table 7 order. Compare the order of the effects and the
   files that get worse, never the WER values with the paper.

## Coverage of the spec

| §06 item | Here | Left for a real checkpoint |
|---|---|---|
| Guard predicates, seek arithmetic | exact | confirm against a patched copy of `transcribe()` |
| Beam, guards, context, VAD at three onsets | simulated | the same grid on long files with reference times |
| Per-window log | full | the same columns from your runtime |
| Repeated n-grams | loops counted as windows with ratio above 2.4 | n-gram counts on real text |
| Room tone and music splice | simulated spans | real room tone and music in a 20 min recording |
| Table 7 order | simulated | your data |

On a real runtime: copy `transcribe()` at the pinned commit, log the same columns, run one
20 min file you may use, and join the rows with your `attribution.py`.

## Run

```bash
cd 06-encoder-decoder-asr/labs/lab-b-seek-guard-telemetry
python -m pytest tests -q
python experiments/run_telemetry.py    # writes results/<stamp>-telemetry/
python experiments/run_ablation.py     # writes results/<stamp>-ablation/
```

## Submit

`report.md`, your `starter/` with the repaired loop, and the `results/` directories you cite.
