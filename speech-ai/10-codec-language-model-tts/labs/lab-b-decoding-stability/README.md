# LAB B — Decoding Stability: RAS, Length Guards and Serving-Path Parity

**Hardware**: CPU (optional GPU for the real checkpoint, not packaged)
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 10.3, Incident 10.1).

## Situation

A team moved its codec LM to a faster serving engine. The YAML did not change, but the
sampler that actually runs did. You will write both published forms of repetition-aware
sampling (RAS) and the length guards, then compare decoding paths on matched sentences and
seeds. Then you will audit a streaming engine that claims to match the reference loop.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/sampling.py`: nucleus truncation, the window, the trigger and the escape for the
   paper's rule and for the port, the exact distribution of the emitted code, one sampled
   step, and the length guards.
2. `starter/decode.py`: the reference loop, and two metrics on recognised words: excess
   n-grams and edit counts.

Provided, read it: `starter/toy_tts.py`, a toy codec LM and a toy recogniser. This is a
**simulation**. Its tendency to repeat is one assumed number, `copy`. The mechanism is that
recent codes become more likely. Every result about repetition is a result about that
assumption, so the experiment sweeps it from 0.

## BREAK

1. Read the `tau 0.15` rows. One rule changes and the other does not. Derive why from $m$.
2. Read the `EOS unmasked` rows. Which error grows? In the `numbers` class one alarm
   looks better at the same time. Which one, and why is that misleading?
3. Read the `numbers` class. A digit token is spoken as several words. What do the guards do?
4. Planted bug: `starter/bugged_engine.py` streams codes in packets with the right settings
   and sane counters. It does not match the reference path. Get your own functions right
   first, because the engine uses them. Then find the bug by measuring. Fix it in place.
   `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Paper RAS and port on synthetic logits | exact and sampled | compare with the sampler file at the pinned commit |
| Path without RAS, same guards | simulated top-k 25 path | one CosyVoice 2/3 checkpoint through both paths, same seeds |
| top-p, `tau_r`, seed, sentence class | top-p fixed at 0.8; the rest in the experiment | your settings, read from the checkpoint's own YAML |
| Repeats, insertions, deletions in ASR transcripts | toy recogniser | a fixed ASR model and normaliser |
| `max_len` / `min_len` hits, duration ratio | experiment | logged per request on every path |
| Dashboards that notice RAS is off | rows to test your dashboard on | your real dashboard |

## Run

```bash
cd 10-codec-language-model-tts/labs/lab-b-decoding-stability
python -m pytest tests -q
python experiments/run_rules.py     # writes results/<stamp>-rules/ (about 1 MB)
python experiments/run_paths.py     # writes results/<stamp>-paths/ (about 1 MB)
```

## Submit

`report.md`, your `starter/` with the repaired engine, and the `results/` directories you cite.
