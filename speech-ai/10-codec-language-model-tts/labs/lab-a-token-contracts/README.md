# LAB A — Token Contracts, Pass Counts and Context Budgets

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 10.1, 10.4, 10.5).

## Situation

A vendor says its codec LM is "three times faster because it needs three times fewer
tokens". You need two tools to check such a claim. The first turns a token contract
$(r, Q, V, G)$ and durations into passes, context and bit rate. The second turns passes
into milliseconds, and shows when that step is allowed.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/contracts.py`: frames, AR steps, NAR passes, context at the last step, bit
   rate, the CosyVoice 2 chain, and FSQ token ids. The constants are in
   `fixtures/contracts.yaml`, copied from the module README. Durations are decimal
   numbers, so convert them with `exact` before you round up.
2. `starter/timing.py`: probe the cost of one step at several contexts, fit a line, and
   predict the time of a whole generation.

Provided, read it: `starter/toy_ar.py`. These are random-weight decoders with a KV cache,
written in NumPy. They produce no speech. Only their cost structure matters.

Two kinds of numbers appear here. Counts are **exact arithmetic**. Times are **real
measurements of the toy decoders on your CPU**. They say nothing about the speed of
VALL-E, CosyVoice or any other real system.

## BREAK

1. Compare "small" and "small+diffusion head" at equal step counts. By what factor do
   their times differ, although the step counts are identical?
2. Move all probe blocks to the start of `run_timing.py`. Run it while something else
   uses the CPU. What happens to the prediction error, and is the cost model to blame?
3. Predict a 30 s target from a cost fitted only on contexts up to 200. Say why it fails or
   survives.

There is no planted bug in this lab.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Calculator for all token contracts | exact | read the constants from the checkpoint you use |
| Pinned configs | README values in a fixture | open the files at the pinned commits and compare |
| Step time against context | measured on toy decoders | the same probe on one open model, with device synchronization |
| Total time, RTF, ±25% claim | measured on toy decoders | the same model, including prefill, NAR passes and codec decoder |
| Model with a diffusion head per step | toy head, 10 inner steps | a real continuous-latent model |

## Run

```bash
cd 10-codec-language-model-tts/labs/lab-a-token-contracts
python -m pytest tests -q
python experiments/run_contracts.py     # writes results/<stamp>-contracts/
python experiments/run_timing.py        # writes results/<stamp>-timing/ (about 20 s)
```

Close other heavy programs before `run_timing.py`. The script prints how far its own probe
blocks disagree. If they differ by more than about 1.3x, run it again and say so.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
