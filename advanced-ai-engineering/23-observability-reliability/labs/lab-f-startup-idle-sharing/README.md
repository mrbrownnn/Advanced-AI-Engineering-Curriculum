# LAB F — Startup Phases, Idle Policy, and Sharing Boundaries

**Hardware**: CPU
**Effort**: 3h (source reading comes from the shared 2h source-trace budget)

Spec: [README §06 LAB F](../../README.md#06-engineering-labs) (Lesson 23.8).

## Situation

A model server is idle for long stretches. Keeping it warm costs money. Scaling to zero
makes the next user wait through a cold start. Sleeping is in between. You must pick a
policy, say what would flip your choice, and say how GPU sharing changes the risk.

The HydraServe phase times in `fixtures/profiles.json` are author-reported numbers quoted
in the module. The other profiles and all gap traces are synthetic. A replay says nothing
about how fast any hardware is.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_policy.py`. Write the flip
condition first. For exponential gaps, say from `P/g` versus `c` which policy wins. Then
say whether a long-tail trace with the **same mean** gives the same answer.

## What to build (`starter/`)

- `phases.py`: critical path over a phase graph, payload bound, saving from a faster phase.
- `policy.py`: the exponential closed form, a per-gap replay, gated policy choice.
- `sharing.py`: fill the MIG/MPS/time-slicing matrix from Lesson 23.8; model plus KV fit;
  the guarded sleep/wake plan.

## Coverage of §06

Variables: gap trace, cache tier (profiles), startup phases, symbolic costs, keep-alive,
sharing choice. Measures: phase path, ready and first-token clocks, cold-affected requests,
timeouts and unfinished starts, idle cost and cold penalty separately, model/KV fit,
isolation and metric blind spots. You must do on real hardware: phase timing, wake time,
sleep cost, node provisioning, colocated latency. Until then they are assumptions.

## BREAK

The experiment already swaps a fetch-dominated profile for a graph-dominated one and
exponential gaps for long-tail ones. Then:
1. Raise the sleep rate until sleep stops winning. Report the value.
2. Make wake time longer than the hard limit. What does the gate do?
3. A proposal gives two tenants time-sliced replicas and exposes `POST /sleep` on the
   public router. Reject it in writing, with each violated boundary.

## Run

```bash
cd 23-observability-reliability/labs/lab-f-startup-idle-sharing
python -m pytest tests -q
python experiments/run_policy.py            # results/<stamp>-policy/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` directory you cite.
