# LAB D key (simulated; no planted code bug)

Healthy TTFT p95 is 6,889 ms (seed 0) in this simulator.

| case | injected | symptom | supported | why others fail |
|---|---|---|---|---|
| 1 | KV capacity 25,000 | 5 refusals, p95 13,777 | capacity | halving patches also lowers p95 (queue rounds shrink) but encoder time per slot is normal |
| 2 | aged process, 30 cache entries | 5 OOM, 11,921 | fragmentation | free total holds the request, no range does; capacity changes nothing |
| 3 | slow preprocessing, 2 workers | 24,309 | host | encoder, KV and allocator signals normal |
| 4 | slower encoder per patch | 13,738 | encoder work | time per slot 4x |
| 5 | mixed shapes | 5 OOM, 16,894 | padding | halving patches removes the OOM too, but per-slot time is normal; request exceeds the whole device, so not fragmentation |
| 6 | 4,096-position blocks | 5 refusals, 13,508 | engine allocation | doubling capacity also works, but valid demand (40,704) is below capacity (60,000) |
| 7 | capacity + slow host | 5 refusals, 48,619 | capacity and host | each fix removes part (to 24,309 and 20,080) |
| 8 | large blocks, ample capacity, slow host | 24,309 | host | waste signature fires (engine) but small blocks change nothing |

## Pre-registered hypothesis (CLM-012)
"Each signal covaries with its intervention and **not** with others'" is **not** supported as
stated: halving patches removes symptom in cases 1, 5 and 6, and doubling capacity fixes case
6. The protocol still separates the cases because it requires the signature as well. In the
simulator, causes were injected as single config changes, so clean separation of the true
cause is largely built in; the cross-effects are the part worth studying.

The reserved-minus-allocated gap is large in every run, including healthy ones: the gap alone
proves nothing.
