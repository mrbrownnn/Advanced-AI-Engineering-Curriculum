# LAB D — Discriminating Diagnosis of a Multimodal OOM

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 21.5, Incident 21.1).

## The situation

Eight incidents. In each one the TTFT rose, or requests ran out of memory, or were
refused. They look alike on a dashboard. You have the telemetry of a healthy run, of the
incident, and of any rerun you ask for with one change. Name the cause or causes of each,
with evidence. Some incidents have more than one.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/`. Fill in the 6 x 6 table: for each
hypothesis, what should move under each intervention, and what would falsify it.

Do not open `fixtures/cases.json` before your diagnosis is committed: it holds the injected
causes as configuration values.

## What to build (`starter/diagnose.py`)

- the one change that tests each hypothesis;
- the largest free range in an allocator snapshot, and when that proves fragmentation;
- a signature test per hypothesis, against the healthy run;
- whether an intervention removed part of the symptom;
- the verdict: **supported only if the signature and the intervention agree**.

The exact thresholds are in the docstrings. `service.py` is given: a **simulated** service
with a toy allocator and block pool. It is not a measurement of any engine or allocator.

## Run

```bash
cd 21-multimodal-ai-systems/labs/lab-d-oom-diagnosis
python -m pytest tests -q
python experiments/run_diagnosis.py
```

## BREAK

The cases are the break. Find one where the signature fires but the fix does nothing, and
one where a fix works but its hypothesis is wrong. Explain both.

## What this package covers, and what it does not

| §06 item | Here | You do on a real system |
|---|---|---|
| Pixel bound | as `half_patches` (encoder patches only; decoder length fixed) | change `max_pixels` |
| Images per request, shape mix, KV capacity, restarts, CPU workers | yes | |
| Allocator configuration | not covered | for example PyTorch allocator settings |
| Encoder spans, padded/valid, refusals, block waste, allocated/reserved, free ranges, idle gaps, TTFT | simulated | stage ledger and `memory_snapshot()` |
| Preemptions, encoder-cache capacity, host span per stage | not covered | engine logs |

The §07 incident also lists a processor/checkpoint mismatch and cold caches. Those are not
among the six hypotheses here; Lab B covers cache identity.

## Submit

`report.md` (sections 1-2 committed first), `starter/`, and the cited `results/`.
