# LAB D — Forgetting and the Release Gate

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 19.6, Incident 19.1).

Do Labs B and C first. The experiments import your `lora.py` and your `losses.py`. The tests
need only this lab.

## Situation

An adapter reaches its target metric and the team wants to ship it. You own the gate. It must
show what the adapted model lost, not only what it gained, and it must say when the evidence
is too thin to decide. You will write the gate, then adapt a toy model in several ways and let
the gate judge every training run.

The base model answers tickets in plain text, does small digit tasks, and refuses harmful
requests under a synthetic rule. The adaptation teaches it a structured record with a new
priority field. Training and evaluation are real. **A toy model forgets far more easily than a
large one**, so the sizes here do not transfer.

## PREDICT gate

The learning rate, epochs, suites, and margins are fixed in `experiments/common.py`. Read them.
Then commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/gate.py`:

1. `delta_from_counts` and `paired_delta`: the paired difference and its interval.
2. `gate_run`: target, general, safety, and over-refusal checks for one training run.
3. `release_decision`: aggregation over independently trained runs.
4. `items_needed`: how large a suite must be before it can resolve its margin.

## BREAK

1. Report the confirmatory table as it is, also where it disagrees with you.
2. `run_stress.py` sweeps learning rate and epochs and stops at the first retention failure.
   It is exploratory. Keep it apart from the confirmatory result.
3. Replace the lower bound in your `gate_run` by the point estimate and count how many
   decisions change. Then put it back.

There is no planted bug in this lab. Lab C has the one for this module.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Two ranks x two target sets, and full fine-tuning | 3 training seeds each | the same design on your model |
| Replay mix | 125 for two settings, 1,000 for one | your own replay data |
| Paired deltas, per-run gate, over-refusal | complete | real suites with frozen versions |
| KL to base on the target task | at the adapted model's own outputs | same procedure |
| Stress sweep | full fine-tuning, one seed | your configuration |
| Run manifest | setting, seed, replay, margins, suite sizes | hashes, data IDs, template, precision |

## Run

```bash
cd 19-model-adaptation/labs/lab-d-forgetting-release-gate
python -m pytest tests -q
python experiments/run_confirmatory.py   # writes results/<stamp>-confirmatory/ (about 15 s)
python experiments/run_stress.py         # writes results/<stamp>-stress/
```

Then go back to Lab C and run `run_poison.py` with this gate.

## Submit

`report.md`, `starter/gate.py`, and the `results/` directories you cite.
