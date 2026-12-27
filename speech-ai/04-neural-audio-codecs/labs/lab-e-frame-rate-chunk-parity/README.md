# LAB E — Low Frame Rate, Crops, and Chunk Parity

**Hardware**: CPU (optional COLAB extension for a real training sweep)
**Effort**: 4h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 4.7, Incident 04.1).

**Needs LAB B**: the experiments import your `quantizers.py`. The tests of this lab do not.

## Situation

Your team trained a 6.25 Hz codec. It sounds bad, and the plan is to declare 12.5 Hz the floor.
At the same time, a service that streams audio from codec frames gets complaints. You will
check the training recipe, the chunking and the streaming before anyone blames the frame rate.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/frames.py`: crop context, the timestamp map, step counts, chunked encoding on the frame
grid, and the mismatch rate by distance to a chunk boundary.

Provided, read them:

- `../_shared/crop_codec.py`: a small codec over log-mel frames, trained on random crops. All frame
  rates get the same nominal bitrate and the same seconds of audio per step.
- `../_shared/wave_codec.py`: a toy encoder from waveform to RVQ codes, 50 frames per second.
- `starter/bugged_stream.py`: the streaming decoder of the service. Its weights are random. It
  is a test object for streaming, so its output is not meant to sound like anything.

## BREAK

1. **Planted bug.** `starter/bugged_stream.py` passes its smoke test: a 60-frame utterance in three
   calls equals the same utterance in one call. In service the quality is worse. Find the
   cause by measurement and fix it in place. `tests/test_break.py` stays red until you do.
2. Reuse a decoder for a second utterance with a full, a partial, and no reset. The experiment runs
   this after a finished and after an interrupted utterance.
3. Map timestamps with 86 Hz in place of 44100 / 512.

## Coverage of the spec

| §06 item | Here | Left for real models |
|---|---|---|
| Rates 50, 12.5, 6.25 Hz; fixed and matched crop | toy codec, trained in seconds | a waveform codec with adversarial losses (GPU) |
| WER and mel distance | phone error of a linear recogniser, log-mel RMSE | WER of an ASR model on decoded audio |
| Chunk windows 0.5, 1, 2, 5 s | toy encoder with short context | DAC `compress` at the pinned SHA against whole-file encoding |
| Streaming reset policy | toy decoder | Mimi and its MLX port, several calls per object |
| AR steps and wall time | real time of small matrix products | a codec language model with attention and caches |

Chunk mismatches *must* vanish beyond the toy encoder's context, by construction. The open
questions are how high they are near the boundary, on which levels, and what breaks the
rule. The run with a loudness step per call shows one answer.

## Run

```bash
cd 04-neural-audio-codecs/labs/lab-e-frame-rate-chunk-parity
python -m pytest tests -q
python experiments/run_crops.py      # about 10 s; writes results/<stamp>-crops/
python experiments/run_parity.py     # about 12 s; writes results/<stamp>-parity/
```

Run `run_parity.py` on a quiet machine. Only its step times depend on the load.

## Submit

`report.md`, your `starter/` with the repaired decoder, and the `results/` directories you cite.
