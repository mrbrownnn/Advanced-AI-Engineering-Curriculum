# LAB D — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_service.py` derives each uniform from (seed, request, cycle, slot). Drafting
position i and accepting position i both use slot i, so they get the *same* number. The
guarantee needs an accept draw that is independent of the draft token (Lesson 5.5,
"Assumptions behind the guarantee").

With p = [0.5, 0.3, 0.2] and q = [0.2, 0.2, 0.6]: token c is drafted when u >= 0.4 but
accepted only when u < 1/3, so it is never accepted. The residual gives c no mass either.
Exact output of the bug: [0.65, 0.35, 0].

| 4,000 requests | First token frequencies | Accepted / proposed |
|---|---|---|
| target | 0.5, 0.3, 0.2 | |
| bugged, gamma 1 | 0.645, 0.355, 0.000 | 0.397 (the rule predicts beta = 0.6) |
| bugged, gamma 3 | 0.656, 0.344, 0.000 | 0.202 |

Shortest route: split acceptance by draft token and compare with min(1, p/q). Token c
shows 0 instead of 1/3. Fix: give acceptance its own slots (the reference uses gamma+1+i)
and keep the draws replayable. A shared generator that is consumed in order would also
fix the distribution but would lose the replay property.

## Exact enumeration

The joint equals the target exactly for gamma 1 and 2. Resampling from the target gives total
variation 63/625 = 0.1008 (gamma 1) and 171/1250 = 0.1368 (gamma 2), and the position 1
marginal [0.40, 0.32, 0.28]. It is smaller for gamma 1 because an accepted draft is then
followed by a correct bonus token.

## Reference surface (simulated times, 48 prompts x 48 tokens per cell)

| Domain, draft, batch | Best gamma by policy | Held-out speedup |
|---|---|---|
| easy, small, 1 / 16 / 64 | 8 / 4 / 2 | 3.33 / 1.86 / 1.24 |
| easy, expensive, 1 / 16 / 64 | 4 / 2 / off | 1.33 / 1.12 / 1.00 |
| hard, small, 1 / 16 / 64 | 2 / off / off | 1.15 / 1.00 / 1.00 |
| hard, expensive, all | off | 1.00 |
| mixed, small, 1 / 16 / 64 | 2 / 1 / off | 1.48 / 1.18 / 1.00 |
| mixed, expensive, all | off | 1.00 |

**Hypothesis: held in this simulation**, and the batch effect follows from the assumed time
model: verification is charged for each extra position, and the fixed base is shared by the
batch. Different time constants would move the crossover.

- Easy, small draft, batch 1, gamma 8: sum(T)/sum(A) = 6.29 ms, mean(T/A) = 10.33 ms. Short
  cycles count as much as long ones in the second number.
- The i.i.d. formula overpredicts in every cell. It charges nothing for the extra verified
  positions or for bookkeeping. Batch 64 shows it best: easy, small, gamma 8 gives 3.79
  against 1.11. Short outputs also cut the last cycle.
- Accepted per proposed falls from 0.92 (gamma 1) to 0.72 (gamma 8) in the easy domain with
  the same models. Later drafts are often never tested, so this rate depends on gamma.
- Assumed memory: 40 concurrent requests without a draft and 30 with one. A per-request
  speedup below 40/30 = 1.33 can therefore lose total throughput when memory is the limit.
