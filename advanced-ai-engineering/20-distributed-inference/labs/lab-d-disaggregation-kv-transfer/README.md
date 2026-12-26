# LAB D — Disaggregation and KV Transfer

**Hardware**: CPU (transfer measured between two local processes; the fleet is simulated)
**Effort**: 3.5h, plus the source trace

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 20.5 and Incident 20.1).
Uses CPU `torch`, already needed since Module 01.

## Situation

A team wants separate prefill and decode pools. The KV of every prompt must then cross a link.
Is that worth it? First you measure what a transfer adds after prefill, for two ways of sending.
Then you put the transfer model into a simulated fleet and compare it with colocated replicas
that use chunked prefill. Last, you audit the report that approved the link.

Two kinds of numbers appear here. Keep them apart in your report:

- **measured**: tail times between two CPU processes on your machine. Not a GPU or network result.
- **simulated**: every goodput, TTFT and TPOT. They follow from the constants in `engine.py`.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Work in this order. Each file has its own test file.

1. `starter/transfer_model.py`: bytes, the tail of one transfer, and the load of the pool's link.
2. `starter/sender.py`: the prefill side of a sequential and of a layer-wise transfer.
3. `starter/disagg.py`: prefill pool, one shared link, decode pool, and the parts of TTFT.

Provided, read them: `engine.py` is one replica with chunked prefill. `workload.py` has the traces,
the colocated baseline and goodput. `link.py` has a fake link for the tests and the real one.

In `workload.Request`, three token counts look alike. `prompt_tokens` is the whole context.
`prefill_tokens` must be computed. `cached_tokens` are already at the decode side and do not move.

## Experiments

- `run_transfer.py`: measured. Four payloads, three prefill lengths, two ways of sending. Run it at
  least three times.
- `run_fleet.py`: four replicas, colocated or split. Both sides are tuned on seed 1 and compared
  on seeds 2 and 3.
- `run_break.py`: failed transfers, then multi-turn sessions.

## BREAK

1. Planted bug: `starter/bugged_link_report.py` is the report that approved one 10 GB/s uplink for a
   pool of prefill replicas. It gives the right answer for a pool of one replica. It is wrong for
   larger pools. Find out how by measuring its output, then fix it in place.
   `tests/test_break.py` stays red until you do. It does not need your other files.
2. Failed transfers: from which share does disaggregation lose its benefit? Compare the two
   recompute chunk sizes. Who pays in each case?
3. Multi-turn traffic: compare resending the whole history, sending only the new part, and
   prefilling the new part on the decode replica. Where does the link become the limit?

## Coverage of the spec

| §06 item | Here | Left for real hardware |
|---|---|---|
| Transfer time, sequential and layer-wise | measured, two CPU processes | GPU memory, NICs, two hosts |
| Prefill and decode pools, ratio, SLO pairs | simulated | goodput of a real deployment |
| Prompt length, link bandwidth | experiment 2 | your trace |
| Cached fraction | `make_trace(..., cached_fraction=)` and experiment 3 | measured prefix reuse |
| Failures and multi-turn | experiment 3 | detection time and retry policy of a connector |
| Link utilization, TTFT parts | experiment 2 | connector telemetry |
| Source trace, KV-connector part | questions in `report.md` section 7 | |

This package has not been run on GPUs or on two hosts.

## Run

```bash
cd 20-distributed-inference/labs/lab-d-disaggregation-kv-transfer
python -m pytest tests -q
python experiments/run_transfer.py     # writes results/<stamp>-transfer/
python experiments/run_fleet.py        # writes results/<stamp>-fleet/
python experiments/run_break.py        # writes results/<stamp>-break/
```

If the processes hang at start on your machine, set `GLOO_SOCKET_IFNAME` to your loopback
interface (`lo` on Linux, `lo0` on macOS).

## Submit

`report.md`, your `starter/` with the repaired report, and the `results/` directories you cite.
