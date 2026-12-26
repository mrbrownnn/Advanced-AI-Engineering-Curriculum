# LAB F — instructor key

No planted bug. BREAK is the profile and gap-shape swaps plus the three tasks.

## Observed reference results (20,000 gaps, mean 600 s; wake 5 s and sleep rate 0.2 assumed)

Start to first token: HydraServe phases 44.7 s (halve fetch first), cached weights 23.2 s
(container), graph-dominated 54.6 s (graph capture).

Cost-only choice, warm or zero policies, HydraServe profile:

| Harm | P/g | exponential | long_tail | periodic_jitter |
|---|---|---|---|---|
| 0 | 0.07 | zero now | zero now | zero now |
| 300 | 0.57 | zero now | K = 120 s | zero now |
| 1800 | 3.07 | always warm | K = 1800 s | K = 900 s |

With the hard gate (at most 1% wait over 30 s): exponential K = 3600 s, long tail always
warm, jitter K = 900 s; with sleep allowed, sleep wins in most of these cells. The gate does
not bind for the cached-weights profile (23.2 s is under the limit).

## Reading

The exponential rows agree with the derivative (P/g against c). The long-tail and jitter
rows do not: the same mean and the same P/g give an intermediate K. So the all-or-nothing
rule is a property of memoryless gaps, not of the service. The exponential agreement is by
construction, since the trace is drawn from the assumed distribution. Always-warm with jitter
gaps appears as K = 900 s because no gap exceeds 720 s.

Sharing: MPS address spaces do not give fault containment; time-slicing gives neither and
loses per-container DCGM attribution. The module states nothing about MIG or MPS metric
attribution: the matrix records None.

BREAK task 1: the winning sleep rate depends on the profile and trace; accept a value the
learner shows with a sweep. Task 2: the gate rejects every sleep policy that leaves more
than the allowed share waiting.

## Source notes (limited to module README §05 and Lesson 23.8)

Level 1 offloads weights to CPU RAM and discards KV. Level 2 discards weights and KV and
backs up other load-time allocations, so it cannot restore weights from a CPU backup. The
endpoints need VLLM_SERVER_DEV_MODE=1 and are development only. Knative: the README says
scale to zero passes several separate gates (stable window, grace, retention, scale-down
delay, Activator routing) and is not a fixed 90 s timer. Anything finer: verify at the
pinned commit.
