# LAB C — Log, Floor, and Chunking Break Tests

**Hardware**: CPU
**Effort**: 2.5h

Spec: [README §06 LAB C](../../README.md#lab-c--log-floor-and-chunking-break-tests) (Lesson 2.4, Incident 02.1).

## Situation

The offline service and the streaming service use the same model and the same filters. On
long calls their features differ. The relative floor is the suspect, because it depends on
the loudest value of the input, and each service sees a different input. You will build the
log step, measure what gain and chunking do to it, and audit a streaming class that claims
to reproduce the offline features.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/logfloor.py`, in this order: `log_energy`, `scale`, `clamped_fraction`, `chunks`,
`scale_per_chunk`, `smoothing`, `pcen`. The tests need nothing else.

The experiment also uses your `framing.py` from Lab A and your `banks.py` from Lab B.

Provided in `../_shared/`: `signals.py` makes synthetic "words" (gliding resonances, no
recorded speech). `toy_asr.py` is a tiny recognizer for them, with an edit-distance word
error rate and a paired interval. `train_toy_asr.py` shows how its weights were made.
**A word error rate here belongs to that toy. It predicts nothing about a real model.**

## BREAK

1. Natural log instead of log10, and a separate peak per chunk: both are in the experiment.
2. PCEN on float audio against audio scaled to the int32 range. The change under gain is
   about the same for both. What does change, and why would a trained model care?
3. Planted bug: `starter/bugged_stream.py` returns final features that should equal the
   offline ones. On many clips they do, exactly. Finish `log_energy` and `scale` first,
   because the class uses them. Find the bug by measuring, then fix it in place.
   `tests/test_break.py` stays red until you do. Use the experiment again after the fix.

## Coverage of the spec

| §06 item | Here | Left for a real checkpoint |
|---|---|---|
| Log, floor and scale of the Whisper contract | exact formula | diff against the pinned `log_mel_spectrogram` |
| Gain, transient, log base, floor rule, PCEN | measured on synthetic clips | your own recordings |
| Chunk length | 0.5 s; change `CHUNK` yourself | your service's chunk length |
| Clamped share per chunk | measured | log it in production |
| WER on 20 clips, paired | toy recognizer | the small pretrained checkpoint named in §06 |

## Run

```bash
cd 02-spectral-features/labs/lab-c-log-floor-chunking
python -m pytest tests -q
python experiments/run_log_floor.py        # writes results/<stamp>-log-floor/
```

## Submit

`report.md`, your `starter/` with the repaired streaming class, and the `results/`
directories you cite.
