# LAB B — Measure an Encoder's True Lookahead

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 11.2). Needs CPU `torch`.

## Situation

A configuration says "640 ms chunk". The captions behave as if the encoder waits for seconds.
A name in a configuration file proves nothing. You will find the true lookahead in two
independent ways: arithmetic on the masks, and changing the future to see what moves. Then you
will check that chunk-by-chunk inference gives the same outputs as the masked forward pass.

The encoder is a tiny random or briefly trained toy. The dependency results are exact for it. The
error rates are results on synthetic symbols, not speech WER.

## PREDICT gate

Fill in `report.md` sections 1-2 and commit them before you run anything in `experiments/`.

## What to build

1. `starter/masks.py`: the chunk mask, the reads of three convolution types, their composition over
   layers, the algorithmic latency, and the WeNet rule for a training chunk size.
2. `starter/probe.py`: perturbation measurements that treat the encoder as a black box. They must
   work on any encoder that you can call.

Provided: `toy_encoder.py` (uses your masks), `toy_task.py` (data, training, error rates).

## BREAK

1. Planted bug: `starter/bugged_stream.py` runs the encoder chunk by chunk with caches. It never
   reads the future, and its outputs look reasonable. They are not those of the masked forward
   pass. Get `masks.py` right first, because the file uses it. `run_lookahead.py` prints the gap by position
   in the chunk: start from that pattern. Fix the file in place. `tests/test_break.py` stays red until you do.
2. `run_chunk_sizes.py` decodes above the trained chunk size, and with fewer left chunks than the
   model ever saw. Decide which of the two is the real danger for this toy.

## Coverage of the spec

| §06 item | Here | Left for a real encoder |
|---|---|---|
| Chunk size, `num_left_chunks`, convolution causality | exact and by perturbation | your runtime's encoder, through the same `probe.py` |
| Output change per position, lookahead in ms | `run_lookahead.py` | perturb real audio after a chunk end. Compute features first: their windows also look ahead |
| WER per chunk size | token error rate on a synthetic task | WER of a trained checkpoint |
| Untrained chunk size and left chunks | two seeds of a toy | the same decode flags on a WeNet model |
| Runtime settings exercise | `algorithmic_latency` does the conversion | read the settings of the runtime you deploy; this module gives no values |

## Run

```bash
cd 11-streaming-speech-systems/labs/lab-b-true-lookahead
python -m pytest tests -q
python experiments/run_lookahead.py      # about 10 s
python experiments/run_chunk_sizes.py    # trains 6 tiny models, about 20 s
```

## Submit

`report.md`, your `starter/` with the repaired stream, and the `results/` directories you cite.
