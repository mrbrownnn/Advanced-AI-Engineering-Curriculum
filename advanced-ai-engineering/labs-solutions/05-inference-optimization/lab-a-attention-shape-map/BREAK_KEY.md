# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted file; the breaks are made by the learner.

## Expected answers

- Guided practice (0, 2 | 4, 1): tile 1 m=2, l=1.1353353, acc=2.1353353; tile 2 m=4,
  l=1.2034380, acc=3.4881345; output 2.89847.
- `m` starting at 0: `test_all_negative_scores` fails. The output itself is still right
  for moderate scores, because the wrong constant cancels in the division.
- No rescale factor: the worked example fails at tile 2 (l and accumulator).
- Unmasked traffic per head, in elements: reference 2·Nq·d + 2·Nk·d + 4·Nq·Nk; tiled
  2·Nq·d + 2·Nk·d·ceil(Nq/t). For large Nq and Nk tiling saves traffic only when t > d/2.

## Reference run (one CPU, float32, one BLAS thread)

| Shape | Tile | Traffic ratio | NumPy time ratio | Attention share |
|---|---|---|---|---|
| tiny decode query | 52 | 0.97 | 1.5 | 90% |
| decode, long cache | 52 | 0.97 | 10 | 95% |
| prefill 128 | 52 | 0.54 | 2.1 | 65% |
| prefill 1024 | 52 | 0.34 | 1.8 | 92% |
| prefill 1024 GQA 4:1 | 52 | 0.34 | 1.6 | 92% |
| prefill 1024 unmasked | 52 | 0.62 | 3.2 | 92% |
| wide head, small chip | 15 | 7.00 | 19 | 50% |
| head does not fit | 0 (fallback) | 1.00 | 1.0 | 19% |
| ragged batch | 52 | 0.31 | 1.3 | 76% |

Times and shares vary by machine. Traffic is deterministic.

**Hypothesis: held only in part.** Traffic fell on the prefill shapes. It hardly moved for
one-query decode, because K and V are read once either way. It rose sevenfold for
d = 256 with a 64 KiB tile budget, because K and V are reloaded for each of the 69
query tiles. NumPy time never improved: each tile pays Python and dispatch cost, and
the byte model does not describe this CPU's caches. The traffic result alone would
have been a false promise of speed. Causal shapes gain an extra saving that comes from skipped
invisible tiles, not from online softmax.

The GPU extension was not executed by the author; no expected values are given.
