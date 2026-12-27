# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; that is in LAB B.
Numbers are from one reference run. Last digits can differ on another machine.

## Frontier (uniform grid, sliced W2, networks = mean of 3 training seeds)

| NFE | Euler, exact field | Heun, exact field | Euler, networks | Heun, networks |
|---|---|---|---|---|
| 1 | 1.421 | cannot run | 1.353 | cannot run |
| 2 | 0.446 | 0.955 | 0.461 | 0.942 |
| 4 | 0.106 | 0.161 | 0.138 | 0.141 |
| 6 | 0.078 | 0.090 | 0.113 | 0.094 |
| 8 | 0.071 | 0.059 | 0.102 | 0.082 |
| 16 | 0.061 | 0.056 | 0.086 | 0.076 |
| 32 | 0.058 | 0.057 | 0.079 | 0.075 |

Floor between two fresh target samples: 0.036 to 0.089.

**Hypothesis: held on this toy.** Heun is worse at 2 NFE, level at 4 for the networks, and
better from 6 (networks) or 8 (exact field). Quality falls sharply below 4 NFE for both.

- From about 8 NFE the differences in sliced W2 are inside the floor. Judge the solvers there by
  `solver_error`: at 16 NFE it is 0.049 for Euler and 0.016 for Heun (networks).
- At high NFE the networks still differ from each other (0.048 to 0.100 with 100 Heun steps).
  That is training error and sampling noise. More NFE does not remove it.
- The crossover is a property of the field and the grid. With shift 3, Heun's solver error on the
  exact field is still worse at 8 NFE (0.397 against 0.200) and at 16 (0.137 against 0.083).
- **Shift 3 hurts this toy**: at 8 NFE Euler goes from 0.102 to 0.120, at 4 from 0.138 to 0.317.
  The shift is used for high-resolution images. It is not a general improvement.
- Path length over straight distance: median 1.51, 95th percentile 4.05. Every training path was
  straight. The network learns the mean of crossing targets, so its paths bend.

## Broken contracts (Euler, sliced W2, mean of 2 training seeds)

| Arm | NFE 2 | NFE 4 | NFE 8 | NFE 32 | NFE 128 |
|---|---|---|---|---|---|
| correct | 0.470 | 0.132 | 0.093 | 0.067 | 0.063 |
| correct, shift 3 | 0.874 | 0.318 | 0.112 | 0.070 | 0.064 |
| flipped t at inference | 0.244 | 0.143 | 0.244 | 0.321 | 0.339 |
| shift 3 on the wrong variable | 0.643 | 0.218 | 0.118 | 0.070 | 0.064 |
| trained with mismatched t | 0.233 | 0.222 | 0.217 | 0.213 | 0.212 |

Expected answers:

- **Flipped t** gets worse with more steps, because the solver follows the wrong field more
  accurately. The spread shrinks to 1.54 (target 2.01). At 4 NFE it is almost level with the
  correct sampler, and at 2 NFE it scores *better*. A test only at few steps would miss it.
- **Mismatched training t** stays near 0.21 at every NFE. Its final loss is 5.32 against 3.79.
  Without a matched run beside it, 5.32 looks like normal convergence.
- **Shift on the wrong variable** ends at the right place with enough steps, because any grid
  from 0 to 1 converges. At few steps it even beats the correct shift here, because shift 3 is a
  poor choice for this toy. Sample quality therefore cannot tell the two apart. The grid can: at
  4 steps the noise levels are 1, 0.5, 0.25, 0.1, 0 instead of 1, 0.9, 0.75, 0.5, 0.
- Rule: an unstraightened model improves smoothly with NFE. A wrong field does not. A wrong grid
  does improve, so log the grid.
