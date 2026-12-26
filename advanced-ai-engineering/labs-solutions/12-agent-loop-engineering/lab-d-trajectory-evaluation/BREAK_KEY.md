# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted-bug file; BREAK is the
damaged-data comparison.

## Reference results (5 seeds)

Share of offered episodes, final answer correct / verified:

| Condition (episodes) | no_retry | blind_retry | verify_first |
|---|---|---|---|
| light (477), all | .48 / .48 | .79 / .69 | .78 / .78 |
| light, lost_write | 0 / 0 | .88 / .40 | .86 / .86 |
| busy (768), all | .46 / .46 | .77 / .67 | .72 / .72 |
| busy, lost_write | 0 / 0 | .94 / .47 | .83 / .83 |
| overload (1235), all | .42 / .42 | .54 / .47 | .48 / .48 |
| overload, lost_write | 0 / 0 | .66 / .31 | .55 / .55 |

| Condition | Policy | Goodput /s | uUSD per success | Extra effects | Handed over | Rejected | Unfinished |
|---|---|---:|---:|---:|---:|---:|---:|
| busy | no_retry | .233 | 125880 | 0 | 348 | 0 | 35 |
| busy | blind_retry | .344 | 99097 | 76 | 83 | 0 | 57 |
| busy | verify_first | .311 | 86340 | 0 | 81 | 0 | 106 |
| overload | no_retry | **.312** | 122452 | 0 | 490 | 26 | 148 |
| overload | blind_retry | .143 | 98853 | 90 | 85 | 254 | 187 |
| overload | verify_first | .131 | 87167 | 0 | 87 | 323 | 187 |

## Did the hypothesis hold?

Yes on `lost_write`, in all three load conditions: the final answer puts blind retry first
(or tied, under light load) and verified success puts verify_first first. The other failure
slices do not change. Part of this is by definition: blind retry repeats every applied
write, and a duplicate is not a verified success. What the definition does not decide is
whether verify_first keeps its lead after paying for a 15 s wait. It does on this slice.

What to look for beyond that:

- The full scores do not agree with each other. Under overload no_retry has the best goodput
  (.312 against .143 and .131) and the worst cost per success, and it hands 490 episodes to
  people. "Which policy is best" needs a declared objective.
- Verified success ignores the SLO. Under overload the retrying policies finish work too late.
- On healthy episodes verify_first loses under load (.58 against .86 for no_retry): its
  waiting holds workers that other episodes need.

## Damaged data: pairs that change order

| Damage | light | busy | overload | Why |
|---|---:|---:|---:|---|
| drop episodes without an answer | 1 | 1 | 2 | no_retry rises from last to above blind_retry: its hand-overs vanish |
| drop failed attempts from cost | 1 | 1 | 1 | no_retry looks cheap once its paid, failed work is gone |
| sum overlapping spans | 0 | 0 | 0 | the size is wrong, the order survives |

The third row limits the claim: every policy has the same fan-out, so the error is similar
for all. The numbers are still wrong in both directions. Light load: 11.92 s summed against
10.07 s elapsed. Overload: 12.72 s against 26.78 s, because the sum has no admission queue.

## Incident 12.1

Final-answer score shows nothing: the text of a duplicated episode is correct. The
separating fields are `effects` against `intended_effects`, and a failed tool span followed
by a second tool span for the same write with no read-back in between.
