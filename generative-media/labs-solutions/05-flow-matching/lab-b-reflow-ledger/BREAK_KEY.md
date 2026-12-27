# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. Numbers are from one reference run. Last digits can
differ on another machine.

## Planted bug

`starter/bugged_pairs.py` reshuffles the starts and the ends with two separate permutations. The
first epoch is in generation order and correct. From the second epoch on, each start is matched
with a random end. That is independent pairing again, so the round retrains the base model.

| | S (3 seeds) | Final loss | Sliced W2 at NFE 1 | Sliced W2 at NFE 32 |
|---|---|---|---|---|
| base | 1.39 to 1.42 | 3.77 to 3.83 | 1.33 to 1.37 | 0.053 to 0.103 |
| reflow, bugged | 1.38 to 1.40 | 3.75 to 3.85 | 1.37 to 1.38 | 0.067 to 0.115 |
| reflow, fixed | 0.002 to 0.005 | 0.002 to 0.004 | 0.092 to 0.121 | 0.063 to 0.106 |

Shortest route: plot the reflow loss. For seed 0 the 25-step means are 0.29, 0.06, 0.04, 3.67,
3.85. The jump is at step 78, and 20,000 pairs / batch 256 = 78 batches: the end of the first
epoch. A deterministic coupling with paths that do not cross has a best loss near 0, so 3.8 is a
statement about the pairing. The bug passes a check of the first batch, a check of both marginals,
and a quality check at 32 NFE. Fix: one permutation for both tensors.

## Reference run (fixed buffer)

| Seed | Base, NFE 1 / 2 / 4 / 8 / 32 | Reflow, NFE 1 / 2 / 4 / 8 / 32 |
|---|---|---|
| 0 | 1.352 / 0.449 / 0.121 / 0.084 / 0.053 | 0.092 / 0.079 / 0.071 / 0.067 / 0.063 |
| 1 | 1.334 / 0.490 / 0.142 / 0.102 / 0.081 | 0.107 / 0.095 / 0.090 / 0.087 / 0.085 |
| 2 | 1.374 / 0.445 / 0.149 / 0.119 / 0.103 | 0.121 / 0.113 / 0.110 / 0.108 / 0.106 |

**Hypothesis: held on this toy.** S falls from about 1.4 to below 0.01, quality at 1-2 NFE
improves in every seed, and at 32 NFE there is a small loss in every seed (0.003 to 0.010). That
loss is well inside the floor (0.036 to 0.089), so three seeds only suggest it.

Cost: 640,000 evaluations for pairs plus 1,152,000 for training = 1,792,000 forward-equivalents.

| Seed | Cheapest acceptable NFE, base / reflow | Break-even samples |
|---|---|---|
| 0 | 32 / none | never |
| 1 | 32 / 4 | 64,000 |
| 2 | 32 / 2 | 59,734 |

Seed 0 fails only because its base is unusually good at 32 NFE: the limit is 0.061 and reflow
reaches 0.063. The 15% margin is smaller than the floor, so the verdict turns on noise. A strong
answer says so and proposes a larger sample or a margin justified by the floor. It does not
change the margin after seeing the result. The base needs 32 NFE here because the experiment only
tries 1, 2, 4, 8 and 32, so a base at 16 NFE could move the break-even point.

## Ablation (seed 0, 1000 training steps unless stated)

| Arm | S | NFE 1 | NFE 32 | Gap to its pair solver | Gap to an accurate solve |
|---|---|---|---|---|---|
| reference: 20,000 pairs, 32 steps | 0.008 | 0.103 | 0.065 | 0.05 | 0.06 |
| pairs from 2 solver steps | 0.002 | 0.456 | 0.449 | 0.03 | 0.71 |
| pairs from 4 solver steps | 0.010 | 0.157 | 0.118 | 0.06 | 0.19 |
| pairs from 8 solver steps | 0.008 | 0.125 | 0.089 | 0.04 | 0.11 |
| 2,000 pairs | 0.007 | 0.102 | 0.065 | 0.05 | 0.07 |
| 300 pairs | 0.007 | 0.105 | 0.066 | 0.08 | 0.09 |
| 100 training steps | 0.042 | 0.183 | 0.076 | 0.12 | 0.12 |
| 300 training steps | 0.026 | 0.142 | 0.072 | 0.08 | 0.09 |
| second round | 0.004 | 0.092 | 0.069 | 0.07 | 0.08 |

- **Pairs from 2 solver steps**: the lowest S of all arms, and the worst samples. The model
  reproduces the 2-step solver (gap 0.03), whose own distance is 0.449. More NFE cannot repair
  it. S measures straightness, not correctness. Always report both.
- **Number of pairs hardly matters here.** The map is 2-D and smooth, and training continues from
  the base weights. Do not carry this to images.
- **Second round**: slightly better at 1 NFE and slightly worse at 32, further from the accurate
  solve of the original model. The direction fits the lesson (errors add up), but one seed and
  gaps this small are not evidence.
