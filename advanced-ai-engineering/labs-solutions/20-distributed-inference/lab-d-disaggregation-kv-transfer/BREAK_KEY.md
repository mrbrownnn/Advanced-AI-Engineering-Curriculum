# LAB D — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_link_report.py` keeps one "free from" time **per prefill replica**. The pool has one
uplink. Transfers of different replicas therefore overlap, and each gets the full bandwidth. The
busy share is then divided by the number of replicas, so it stays below 1 and looks healthy.

300 transfers of 2.6 GB on average (+-50%), 10 GB/s, seed 0:

| Replicas | Transfers/s | Mean tail, bugged / correct | Busy, bugged / correct | Peak in one second, bugged |
|---|---|---|---|---|
| 1 | 3 | 0.499 / 0.499 s | 0.67 / 0.67 | 10.0 GB |
| 2 | 3 | 0.280 / 0.499 s | 0.34 / 0.67 | 16.8 GB |
| 4 | 1 | 0.266 / 0.300 s | 0.06 / 0.23 | 10.7 GB |
| 4 | 3 | 0.266 / 0.499 s | 0.17 / 0.67 | 17.3 GB |
| 4 | 6 | 0.268 / 11.5 s | 0.34 / 1.00 | 28.6 GB |

Shortest route: add up the bytes sent in one second and compare with 10 GB. Or notice that the same transfers
give a shorter tail when more replicas send them. The report's tail for a pool of four is the tail of a lone
request (0.265 s) at every rate. Fix: one free time for the uplink, and divide the busy time by the span only.
This is the error of Lesson 20.5: one request's transfer time was used to size a link for a pool.
At 6 per second the offered load is 1.6 and the queue grows without end.

## Transfer: measured

**Measured between two local CPU processes: 10-core Apple laptop, macOS, Python 3.12, torch 2.16.0, Gloo,
16 layers. Not GPU or network numbers.** Four launches: setup 142 to 302 us, bandwidth 10.3 to 13.0 GB/s.
Tail in ms, range of the launch medians (stand-in prefill of about 14 to 27 ms):

| Payload | Sequential | Layer-wise | Layer-wise model |
|---|---|---|---|
| 64 MiB | 5.3 - 6.8 | 0.42 - 0.59 | 0.47 - 0.71 |
| 256 MiB | 20.6 - 28.6 | 7.5 - 15.1 | 1.7 - 11.1 |

- With a prefill long enough, the layer-wise tail is one layer plus setup. At 64 MiB it is about 12 times
  shorter than the sequential one.
- Without compute both modes take the same time. Layer-wise sending does not make the link faster.
- At 256 MiB the link needs longer than the prefill, so more than one layer is left. The model misses
  most here (11.2 against 1.7 ms in one launch). The sender computes and copies on the same CPU, which
  the model does not include. In that launch the prefill also took 27 ms and not 16 ms. That is a
  plausible cause, not a proven one.

## Fleet: simulated goodput, requests/s (four replicas, layer-wise, mean of seeds 2 and 3)

| Prompt | Rate | SLO | Colocated (chunk) | 10 GB/s (link load) | 40 GB/s | 160 GB/s |
|---|---|---|---|---|---|---|
| long, 8000 | 2 | strict TPOT | 1.90 (256) | 1.90 (0.52) | 1.90 | 1.90 |
| long | 3.5 | strict TPOT | 3.08 (512) | 2.97 (0.92) | 3.27 | 3.27 |
| long | 5 | strict TPOT | 2.98 (2048) | 1.00 (1.31) | **4.88** | 4.88 |
| long | 6.5 | strict TPOT | 1.53 (1024) | 0.27 (1.70) | **6.13** | 6.13 |
| long | 5 | tight TTFT | 4.78 (2048) | 0.17 | 4.56 | 4.56 |
| long | 6.5 | tight TTFT | 5.86 (2048) | 0.12 | 5.27 | 5.27 |
| short, 500 | 20 | both | 19.88 | 19.88 | 19.88 | 19.88 |
| short | 50 | tight TTFT | 50.35 (512) | 42.48 (0.82) | 49.96 | 49.95 |
| short | 80 | tight TTFT | 5.41 (2048) | 0.83 (1.31) | 2.51 | 2.51 |
| short | 50 | strict TPOT | 5.38 (1024) | 19.14 | 18.88 | 18.88 |

Strict: TTFT 2 s, TPOT 20 ms. Tight: TPOT 100 ms, TTFT 1 s for long and 0.15 s for short prompts.

**Hypothesis (CLM-027): both parts held in this simulation, with two limits.**

- Long prompts with strict TPOT: disaggregation wins when the link has room and the load is high.
  At 2 requests/s it ties. At 10 GB/s it is slightly worse at 3.5 requests/s (link load 0.92) and far worse above.
- Short prompts with tight TTFT: it matches or loses.
- Not covered by the claim: short prompts with strict TPOT at 50 requests/s also gain (18.9 against 5.4).
  In this grid the TPOT limit decides more than the prompt length.
- Going from 40 to 160 GB/s changes nothing. The transfer part is already 5.9 ms of a TTFT near 570 ms.
- TTFT parts at 3.5 requests/s (ms): wait 160, prefill 390, transfer 667 at 10 GB/s and 5.9 at 40 GB/s, admission 5,
  first step 10.5.
- The outcome depends on the assumed constants: base step 10 ms, 0.2 ms per sequence, 20,000 prefill
  tokens/s. With these, a chunk of 512 tokens adds 25.6 ms to a step. That is above a 20 ms TPOT by itself.
  A learner who changes them can get another result.

## BREAK: simulated

Failed transfers, 3.5 requests/s, 40 GB/s, three seeds. Colocated reaches 2.97.

| Failed | Goodput, recompute chunk 128 | chunk 512 | Healthy requests that meet TPOT (128 / 512) |
|---|---|---|---|
| 0% | 3.31 | 3.31 | 100% / 100% |
| 5% | 3.23 | 3.29 | 100% / 100% |
| 10% | 3.17 | 3.27 | 100% / 99% |
| 20% | 2.98 | 3.14 | 100% / 97% |
| 40% | 2.36 | 2.73 | 100% / 89% |

The benefit is gone near 20% with chunk 128, and between 20% and 40% with chunk 512. A small chunk makes the
failed request pay (its TTFT). A large chunk makes its neighbours pay (their TPOT).

Multi-turn sessions, 1:3 split, 10 GB/s, goodput in requests/s:

| Sessions/s | Link load when resending | Colocated | Resend all | Send new | Append on decode |
|---|---|---|---|---|---|
| 1.0 | 0.39 | 3.77 | 3.77 | 3.77 | 3.77 |
| 1.5 | 0.61 | 6.01 | 5.81 | 6.01 | 6.01 |
| 2.0 | 0.84 | 8.29 | 4.48 | 8.29 | 8.29 |
| 3.0 | 1.30 | 12.63 | 4.07 | 12.63 | 12.63 |

Resending the history fails before the average load reaches 1, because arrivals come in bursts. The other
three tie at the offered rate, so this sweep does not rank them. History in memory is free
in this model, and returning to the replica that holds it is free too. Both favour them.

## Incident 20.1

Link saturation can explain a bimodal long-prompt TTFT and idle decode replicas. Failed loads with recompute on
the decode side can explain periodic stalls there. A doubled TPOT p99 fits neither
by itself, because the transfer is over before decode starts: look at the cross-node hops, the stage
balance and the number of circulating batches. The rising cache hit rate fits prefix
affinity and does not exclude a hotspot. Separate the two transfer causes with bytes per second on the link and
the load-error count.

## Source trace (limited to what the module README records at the pinned commit)

1. Scheduler side: `get_num_new_matched_tokens`, `update_state_after_alloc`, `build_connector_meta`,
   `request_finished`. Worker side: `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`.
   The README does not state the side of `get_block_ids_with_load_errors` in words; its diagram shows
   the worker reporting to the scheduler. Verify at the pinned commit.
2. The number of prompt tokens that can be loaded from external KV. It must count only the prefix that is
   loadable at call time. `None` means: ask again later.
3. `request_finished`. The blocks must stay alive while they are still being sent.
4. `get_block_ids_with_load_errors`. It reports blocks. The simulator is coarser: it loses the whole
   request's KV, finds out at the end of the transfer, and recomputes on the decode replica. What the runtime
   does after a report: verify at the pinned commit.
5. Not established: transport, recovery and timing of any concrete connector. Only interfaces and
   docstrings were read, and the order of the calls in the README diagram is inferred.
