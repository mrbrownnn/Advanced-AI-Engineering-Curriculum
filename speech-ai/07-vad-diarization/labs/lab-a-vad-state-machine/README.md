# LAB A — VAD State Machine and Window-Size Replay

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 7.1 and 7.2).

## Situation

A benchmark says a neural VAD collapses at 20 ms frames. Before anyone replaces the model,
you must find out whether the model failed or the test harness did. You also need segments
you can explain: when a word is lost, you should be able to name the parameter that lost it.

You will write the segment rules, the window construction, and the metrics. Then you replay
stored scores through them.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/vad.py`: frame energy, the state machine, the two frame-count formulas, and three
   ways to cut 20 ms frames into the 512-sample windows the model accepts.
2. `starter/vad_metrics.py`: AUC, F1, the all-speech baseline, and detection error rate.

Provided, read it: `../_shared/vadkit.py` generates the audio and holds the toy VAD. The toy
is a small recurrent network trained on synthetic sound. It keeps two properties of a
streaming VAD: a native window of 512 samples, and a state carried between windows.
`fixtures/train_toy_vad.py` shows how its weights were made. You do not need to run it.

**The toy is not Silero.** The audio is synthetic: pitch pulses through three resonators,
plus white noise, babble, or chords. An AUC here is a result about this toy.

## Experiments

- `run_window_protocol.py` keeps recordings and weights fixed. It changes the windows
  (native, zero-padded, re-chunked) and the state policy (kept, reset at every window).
- `run_segment_rules.py` runs the model once per recording and replays the stored scores
  through seven rule sets.

Look closely at one arm. "Native read at 20 ms" uses the same scores as the 32 ms reference,
read on a finer grid. Say in your report what that arm can and cannot prove.

## BREAK

`run_segment_rules.py` contains the four breaks of the spec: babble at -5 dB, 8 kHz audio on
the 16 kHz path, `threshold=0.1`, and a speech-heavy set. For each one, name the number that
reveals the problem and one number that hides it. This lab has no planted bug; Lab D has one.

## Coverage of the spec

| §06 item | Here | Left for the real model |
|---|---|---|
| State machine and duration rules | exact, on the Lesson 7.1 track | same probabilities through `get_speech_timestamps_from_probs` at the pinned commit; the lists must match exactly |
| Padding when two segments nearly touch | the rule stated in `segments` | check it against the pinned source |
| Window protocol and state reset | experiment on the toy | the same arms with Silero weights |
| SNR and noise family | synthetic | recorded noise and speech with references |
| AUC, detection error rate, F1, prior | experiment | the same table on your data |

CLM-030 is a statement about Silero. Only the right-hand column can test it.

## Run

```bash
cd 07-vad-diarization/labs/lab-a-vad-state-machine
python -m pytest tests -q
python experiments/run_window_protocol.py   # about 10 s
python experiments/run_segment_rules.py     # about 2 s
```

Needs `torch` (CPU) for the toy VAD.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
