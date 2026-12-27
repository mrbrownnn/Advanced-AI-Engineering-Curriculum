# LAB C — Runtime Parity Replay

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 6.6, Incident 06.1).

**Needs Lab B.** The replay runs your Lab B guards, seek rule and repaired loop. Finish
`lab-b-seek-guard-telemetry` first.

## Situation

You must move a transcription service to another runtime with the same weights. The team
says "we copied all the thresholds". You will find out which guards are really active, line
the settings up, and separate the difference that settings explain from the difference
that belongs to the runtime.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/ratios.py`: the compression ratio on token-id bytes, and a threshold matched to
   the decisions of the text ratio.
2. `starter/parity.py`: active guards, alignment, one-change-at-a-time variants, a symmetric
   disagreement measure, and the first point where two outputs part.

Provided, read it: `runtimes.py`. The four "runtimes" are **four configurations around one
simulated decoder** (Lab B's `toy_longform.py`). No library is called. The docstring lists
which defaults come from Lesson 6.6 and which are assumed. An assumed 10% of windows decode
differently between runtimes, in place of numeric differences.

Because the decoder is shared, two aligned sequential runtimes must agree except for that
10%. That part is true by construction. The open questions are which setting carries the
gap, what alignment does to the *batched* runtime, and whether agreement means quality.

## BREAK

`run_parity.py` runs these at the end:

1. Incident 06.1: copy the three thresholds into the `transformers` configuration and
   forget the temperature tuple. What does `active_guards` say?
2. Add the tuple, with 2.4 on token bytes and then with 1.35. If the rows are equal, use
   `run_ratios.py` to find which loops would separate them.
3. Go from sequential to batched, then turn `vad_filter` and `without_timestamps` back one
   at a time and together. Before you believe the silent-insertion column in a row without
   timestamps, ask what `silent_insertions` needs from a segment.

## Coverage of the spec

| §06 item | Here | Left for real runtimes |
|---|---|---|
| Ratio on text bytes and token bytes | exact, on toy word ids | the same table with the real tokenizer |
| Default and aligned parameters | simulated decoder | pinned `openai/whisper`, faster-whisper (both modes), `transformers` with one checkpoint |
| Word diff, insertions, guard firings, WER | simulated | real files with reference times |
| Real-time factor | simulated from assumed costs | measured, with synchronization and warm-up |
| Batched defaults one at a time | simulated | the only evidence that can speak about issue #1179 |

On real runtimes: pin the three versions, dump each full parameter set, run the same 16 kHz
array through all of them, and feed the segments to your `parity.py`.

## Run

```bash
cd 06-encoder-decoder-asr/labs/lab-c-runtime-parity
python -m pytest tests -q
python experiments/run_ratios.py       # writes results/<stamp>-ratios/
python experiments/run_parity.py       # writes results/<stamp>-parity/, about 10 s
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
