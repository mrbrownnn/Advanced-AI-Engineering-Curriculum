# LAB D — Ingestion Contract Guard and Release

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 1.4 and 1.6; Incident 01.1).

## Situation

Audio arrives from many sources and one model reads it all. A bad file does not crash
anything. It only makes the output worse. You will build a guard that judges each file from its
array and two header facts. Then you will measure what each fault costs, and find out
what the guard cannot see. Finally you will audit a new ingestion service that passes every rule.

**Do LAB C first.** The guard calls your `integrated_lufs`.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/guard.py`: the bandwidth estimate, the share of empty time-frequency cells, the
statistics, the rules, a replay tool that finds the first divergent stage, and stage yields.

Provided, read them: `corpus.py` makes the clean clips and the seven faults and has the rate
converter. `../_shared/toy_asr.py` is the toy recogniser. The codec fault is a toy that
empties weak bins. It is not MP3.

The hole rule is not on the §06 list of statistics. It is off in the default `Contract`, and the
experiment reports results with and without it.

## BREAK

1. Planted bug: `starter/bugged_ingest.py` is the new ingestion service. Its output has the
   right length, level, and band, and the guard accepts it. The audio is wrong. Find the bug by
   measuring, then fix it in place. `tests/test_break.py` stays red until you do.
2. Mix sources in the proportions of Lesson 1.6 and compare the header rate with the
   measured bandwidth (`run_guard.py`).
3. Change the converter from version 1.0 to 1.1 between two builds. Does a rule notice?
   Does a replay?

## Coverage of the spec

| §06 item | Here | Left for real data and models |
|---|---|---|
| Seven injected faults | experiment, synthetic | the same faults on 100 real clean clips |
| MP3 round trip | toy codec | a real encoder at your bitrate |
| Guard statistics, detection, false alarms | experiment | thresholds from your own corpus |
| People's Speech mix | rates from Lesson 1.6; the hidden narrowband share is assumed | real files |
| Library version change | two filter settings | two pinned library versions |
| Paired WER with intervals | toy SER | a pretrained ASR model, paired per utterance |
| Manifest | the statistics per clip in `raw.jsonl` | source codec, commits, and filter decisions |

## Run

```bash
cd 01-digital-audio-signals/labs/lab-d-ingestion-guard
python -m pytest tests -q
python experiments/run_guard.py    # writes results/<stamp>-guard/
python experiments/run_cost.py     # writes results/<stamp>-cost/
```

## Submit

`report.md`, your `starter/` with the repaired service, and the `results/` directories you cite.
