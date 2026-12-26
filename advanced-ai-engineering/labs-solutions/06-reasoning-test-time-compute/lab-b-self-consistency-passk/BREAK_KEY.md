# LAB B — Instructor Key

Open only after submitting the lab report. This lab has no planted bug; the module's planted
bug is in Lab C. Numbers are from the reference run with default arguments (150 items per
stratum, n=15, `lam` 0.01 per extra candidate, tie counted as wrong). Simulation only.

## Did the hypothesis hold?

Yes on both parts. Oracle success over the whole population rises from .27 (k=1) to .73 (k=15).
Selected accuracy depends on the stratum and on the tie rule.

| Independent draws, k=1 to k=15 | oracle | selected | net utility at k=15 |
|---|---|---|---|
| easy | .69 to 1.00 | .69 to 1.00 | +.173 [+.100, +.247] |
| split | .26 to .99 | .26 to .52 | +.120 [+.027, +.220] |
| trap | .14 to .93 | .14 to .01 | -.267 [-.327, -.213] |
| unreachable | 0 | 0 | -.140 |
| all | .27 to .73 | .27 to .38 | -.028 [-.063, +.007] |

The strata were chosen, so the trap result follows from its answer scores. The size of the
effect on the mixed population, and whether voting pays for itself, do not follow at a glance.
Averaged over all items, no width gives a net gain whose interval excludes zero.

## Expected explanations

- Pooled IID at k=15 is .99; the per-item value is .73. The correctness correlation is .32 over
  all items and between -.00 and .04 inside each stratum. The gap comes from unequal
  difficulty, not from a broken sampler.
- The correlation does not warn about the trap: it is about 0 there. Agreement among wrong
  candidates does (.59, against .18 to .19 in the other strata).
- Worked Example B and the practice table are reproduced exactly.

## BREAK answers

1. `greedy` and `shared_seed`: correlation 1.00, and pass@15 equals pass@1 (.47 and .27) while
   the pooled formula claims 1.00 and .99. `copy_previous`: at k=3 `pass@k` is .45 and
   `oracle` is .36. Neighbouring candidates resemble each other, so the first three are not a
   random subset of the fifteen. Model 3 no longer describes a run of three; the observed
   oracle over the real first k does.
2. `strip-only` splits equal values: single accuracy falls from .28 to .10. `digits-only`
   changes "1024.0" to "10240" and "2048/2" to "20482"; accuracy falls to .19. Agreement among
   wrong answers falls too, so the dependence audit is only as good as the normalizer.
3. No. At k=5 the net is -.005 [-.040, +.028] with ties wrong and +.037 [+.005, +.070] with
   ties resolved by the first draw. Under "ties wrong", three votes are worse than one
   (.25 against .27), because three different answers return nothing.
4. One greedy answer scores .47; voting over 15 samples scores .38. In this solver a plurality
   vote is an estimate of the most likely answer, and greedy returns that answer directly. A
   real model decodes token by token. Its greedy text need not end in the answer with the
   largest total probability, so this ranking does not transfer.
