# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug file; the breaks are
settings. Planted bugs are in labs A and E.

## Hypothesis: held only in part

**Masking.** The mean over 200 utterances is within 0.01 of 1 - (1 - p)^M in every cell with
T >= 500, so this part held. It is a claim about the mean. A single utterance at T = 500 has a
standard deviation of 0.025 (p = 0.065) or 0.029 (p = 0.08), so one utterance often misses the 0.02 band.
At T = 25 the mean is 0.568 against 0.489: starts are packed into the few places where a whole span fits.

**Losses at random initialization.** The 5% claim **fails for small vectors**, at kappa = 0.1:

| d | Contrastive, K = 100 (ln 101 = 4.615) | Clusters, C = 100 (4.605) | Clusters, C = 500 (6.215) |
|---|---|---|---|
| 16 | 7.214 (+56%) | 7.259 (+58%) | 8.970 (+44%) |
| 64 | 5.366 (+16%) | 5.311 (+15%) | 7.003 (+13%) |
| 256 | 4.805 (+4.1%) | 4.801 (+4.3%) | 6.391 (+2.8%) |
| 768 | 4.676 (+1.3%) | 4.680 (+1.6%) | 6.291 (+1.2%) |

Reason: the cosine of two random vectors has variance 1/d. Divided by kappa, the logits have
variance 1 / (d kappa^2). The loss exceeds chance by about half of that: 0.195 at d = 256 (observed
0.19). ln(K+1) needs *equal* logits, not just uninformative ones. At kappa = 1 all cells are within 1%.
With K = 20 even d = 256 misses the band (+5.7%), because chance itself is lower.
A real network at initialization has outputs that are similar across time, which makes the logits
more equal. This table does not measure that.

## Breaks

1. p = 0.065 pasted as `mask_prob`: 6.3% masked, mean span 10.4 frames, against 49% and 14.7.
   Log line: realized masked fraction per batch.
2. Toy quantizer, 250 steps, three seeds, perplexity out of 32:

| Diversity weight | Final perplexity | Final contrastive loss |
|---|---|---|
| 0 | 19.0, 17.6, 20.6 | 2.61, 2.45, 2.60 |
| 0.1 | 27.1, 26.2, 28.0 | 2.62, 2.63, 2.58 |
| 1.0 | 31.4, 30.8, 31.6 | 2.75, 2.80, 2.74 |

   Without the term, perplexity falls by more than a third while the contrastive loss is as good or
   better. The toy does **not** collapse fully in 250 steps. Do not accept "it collapsed" as an answer.
3. BEST-RQ, codes used out of 512 (perplexity in brackets):

| Input offset | Normalized | Raw |
|---|---|---|
| 0 | 511 (461) | 510 (454) |
| 1 | 511 (461) | 460 (272) |
| 5 | 511 (461) | 47 (10) |
| 20 | 511 (461) | 7 (3) |

   The offset adds the same vector to every projection, so all frames point the same way. At offset 1
   the count of used codes looks fine (460) and only the perplexity shows the problem.

## Expected answers

- Loss near 4.6 for a long time: nothing learned, or all targets alike with the identical ones not
  removed. Codebook perplexity separates them.
- Low contrastive loss with low perplexity is not a success: fewer codes make an easier task.
