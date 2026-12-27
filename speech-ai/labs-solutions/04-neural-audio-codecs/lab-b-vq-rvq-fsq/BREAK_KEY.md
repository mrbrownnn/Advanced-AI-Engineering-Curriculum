# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference run (toy autoencoder, 300 steps, mean of 2 seeds, held-out frames)

| Recipe | Bits | Perplexity / K per level | Dead entries | RMSE (dB), all levels | Commitment gradient per level |
|---|---|---|---|---|---|
| base: 4 x 64, EMA, lookup 4 | 24 | .80 .76 .78 .83 | 0 0 0 0 | 2.42 | .038 .010 .003 .002 |
| no detach | 24 | .81 .73 .77 .84 | 0 0 0 0 | 2.53 | .017 **0 0 0** |
| gradient codebook | 24 | .36 .74 .61 .50 | 28 0 1 12 | 2.73 | .050 .009 .003 .001 |
| no dead-code replacement | 24 | .51 .76 .76 .71 | 16 0 0 0 | 2.50 | .034 .008 .003 .001 |
| lookup in the full latent (32) | 24 | .83 .72 .75 .80 | 0 0 0 0 | **1.45** | .029 .015 .011 .008 |
| full latent, no replacement | 24 | .41 .76 .72 .77 | 26 0 0 0 | 1.53 | .040 .017 .012 .009 |
| level 2 far, with replacement | 24 | .81 .76 .78 .83 | 0 0 0 0 | 2.39 | |
| level 2 far, no replacement | 24 | .53 .32 .73 .73 | 12 28 0 0 | 2.51 | |
| 8 levels of 8 | 24 | .85 to .99 | 0 | 2.55 | |
| one VQ of 256 | 8 | .74 | 7 | 2.66 | |
| one VQ of 256, no replacement | 8 | .19 | 182 | 3.08 | |
| FSQ 8x6x5 (240 codes) | 7.9 | .42 | 42 | 3.46 | |

## Hypothesis

- **Zero gradient without the detach: held, exactly 0.** It follows from algebra:
  dr1/dz = I - I. The run confirms the implementation, not the claim.
- **FSQ usage exceeds VQ usage: did not hold in general.** With dead-code replacement the VQ
  uses far more of its codebook (0.74 against 0.42). Without replacement the order flips
  (0.19 against 0.42). So the claim is about what FSQ gets with no usage machinery, not
  about a maximum. The FSQ paper reports close to 100% usage in its own setting. A short
  training run on narrow synthetic data does not contradict that, and does not support it.
- The two also differ in lookup dimension (3 against 4), so RMSE is not a clean comparison.

## Expected answers

- **The missing detach is hard to see.** The final RMSE rises by 0.11 dB (about 5%), usage stays the same,
  and nothing crashes. Only the gradient per level shows it.
- **A second effect of the detach.** With it, every level output passes the decoder gradient
  to z, so the encoder receives it Q times (a test checks the factor 3 for three levels).
  Without it, the encoder receives it once. The two recipes thus differ in two ways. To
  separate them, apply one straight-through step to the summed codes and keep the detached
  residual for the commitment losses.
- **Lookup dimension.** Replacement keeps usage high in both. The full latent gives a *lower*
  error here, since 4 dimensions are a bottleneck for this data. DAC's benefit concerns
  usage at 1,024 entries on real audio. This toy does not reproduce it.
- **Far start.** With replacement the level ends with normal usage. Without it, 28 of 64
  entries stay dead. An entry with no latents has total and count decaying together, so
  their ratio never moves.
- **Gradient codebook.** It has no replacement in this lab, so compare it with "no
  dead-code replacement", not with the base.
- **8 levels of 8** come close to 4 levels of 64 with 64 stored vectors in place of 256.
