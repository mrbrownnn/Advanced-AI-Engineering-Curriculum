# LAB D — TTS Panel and Speed Report

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 12.6, 12.7).

**Finish Lab A first.** This lab imports `align` and `tokens` from your Lab A `harness.py`.

## Situation

Two TTS systems compete. System P gives clean audio, but the voice drifts away from the
prompt speaker. System Q stays closer, but copies the background noise of the prompt. You
will score both with several instruments and see which conclusions survive. Then you will
report the speed of a server, and find out why its load test looks too good.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/tts_metrics.py`: cosine SIM, two text cleanups, ASR errors, a paired interval, a
   verdict, and the search for instrument swaps that reverse a ranking.
2. `starter/speed.py`: RTFx, nearest-rank percentiles, a rule for when a percentile may be
   reported, a latency summary that keeps timeouts, and tail exposure per session.

Provided, read them: `voices.py` has the synthetic voices, both TTS systems, a lossy vocoder
and two embedders. `transcribers.py` has the input texts and two ASR models.

What is real here and what is not:

- **SIM** is computed on real (synthetic) audio by two small trained embedders. They are not
  WavLM or ECAPA. A "speaker" is a set of numbers.
- **ASR transcripts are simulated** from assumed error rates. The WER verdicts follow from
  those rates and from sampling noise.
- **All times are simulated** from assumed batch costs. Nothing sleeps.

## BREAK

1. `run_panel.py` compares the output with the raw prompt and with a resynthesized prompt.
   Look at the ceiling too: a second natural clip of the same voice.
2. `run_speed.py` compares batch 1 with batch 32, with and without a waiting window.
3. Planted bug: `starter/bugged_loadtest.py` serves requests in the right order, and its RTFx
   is right. Its latency report is wrong. Run `run_speed.py` before you repair it and ask
   which numbers cannot be true. Fix it in place. `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for real systems |
|---|---|---|
| SIM under two embedders, two prompt kinds | toy embedders, synthetic voices | WavLM-large SV and ECAPA-TDNN on two real TTS systems |
| ASR-WER, two ASR models, two cleanups, pooled and mean | simulated transcripts | two pinned ASR checkpoints on the real outputs |
| RTFx, p50/p95/p99, n, timeouts | simulated server | 1,000 or more single requests at two loads on your hardware |
| Batch size and offered load | experiment | your production batch size |

Use only voices whose owners agreed to be cloned when you repeat this with real speech.

## Run

```bash
cd 12-speech-evaluation/labs/lab-d-tts-panel-speed
python -m pytest tests -q
python experiments/run_panel.py    # writes results/<stamp>-panel/
python experiments/run_speed.py    # writes results/<stamp>-speed/
```

## Submit

`report.md`, your `starter/` with the repaired load test, and the `results/` directories you cite.
