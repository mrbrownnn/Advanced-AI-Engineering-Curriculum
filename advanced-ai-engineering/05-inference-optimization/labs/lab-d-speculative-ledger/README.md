# LAB D — Speculative Decoding Reward/Cost Surface

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 5.5-5.7).

## Situation

Two questions decide whether speculative decoding may ship. Is the output still
distributed like the target model? Is it faster, once every cost is counted? You will
answer the first with exact fractions and the second with a cycle ledger. Then you will
audit a service that claims to answer yes to the first.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/speculative.py`: the acceptance rule, the residual, an exact enumeration of
   two positions, and one sampled cycle. Use plain Python arithmetic, so that
   `fractions.Fraction` stays exact and the check needs no tolerance.
2. `starter/ledger.py`: rates with their denominators, the i.i.d. model, the memory
   limit, a bootstrap over prompts, and the enable/disable policy.

Provided, read them: `toy_lm.py` has the toy models, three domains, and the time model.
`engine.py` runs your `verify` and records each cycle.

The tokens are really sampled. **The times are simulated** from the numbers in
`toy_lm.Times`. A speedup here is a result about those numbers, not about any device.

## BREAK

1. Set `resample="target"` in the enumeration. The result still sums to 1. Which check fails?
2. Planted bug: `starter/bugged_service.py` runs, its counters add up, and requests
   replay correctly. Its output is not distributed like the target. Get your
   `accept_prob` and `residual` right first, because the service uses them. Then find
   the bug by measuring, not by reading alone: record cycles and compare them with what
   Lesson 5.5 predicts. Fix it in place. `tests/test_break.py` stays red until you do.
3. Find where speculation loses: a hard domain, an expensive draft, a large batch. Name
   the ledger term that grew in each.

## Coverage of the spec

| §06 item | Here | Left for a real model and server |
|---|---|---|
| Exact rule, enumeration, broken variant | exact | the same check for your runtime's variant |
| Proposal length, draft cost, domain, batch | experiment | real drafts, prompts, and scheduler load |
| Component times | simulated | measured with device synchronization |
| Output length and sampling settings | fixed; change `MAX_NEW` and `tables()` yourself | your workload |
| Memory and concurrency | arithmetic on assumed sizes | measured allocation |
| Client event timing | longest gap per cell | streamed timestamps |
| Policy by stratum, held-out check | experiment | goodput under load |

## Run

```bash
cd 05-inference-optimization/labs/lab-d-speculative-ledger
python -m pytest tests -q
python experiments/run_enumeration.py     # writes results/<stamp>-enumeration/
python experiments/run_surface.py         # writes results/<stamp>-surface/ (about 15 MB)
```

## Submit

`report.md`, your `starter/` with the repaired service, and the `results/` directories you cite.
