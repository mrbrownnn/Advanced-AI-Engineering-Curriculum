# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_init.py` sets the adaLN layer to zero (correct) and also sets the output
projection of the attention and of the MLP to zero. Each choice alone gives an identity start.
Together they stop learning. A residual branch adds `gate * branch`:

- the gradient of the gate is proportional to the branch output, which is 0;
- the gradient of the branch weights is proportional to the gate, which is 0.

Both stay at zero forever. Every block remains the identity. The patch embedding, the timestep and
class embeddings and the output layer still learn, so the loss falls, but no information moves
between tokens.

| Held-out loss after 300 steps, seeds 0 / 1 / 2 | |
|---|---|
| predict zero | about 1.0 |
| bugged | 0.200 / 0.201 / 0.201 |
| repaired | 0.064 / 0.061 / 0.068 |

Shortest route: sum the absolute gradients per block. In the bugged run they are exactly 0 at every
step, while the patch embedding has a nonzero gradient. A second route: after training,
`block(h, c)` still equals `h` exactly. Fix: delete the loop that zeroes the two projections and keep
the adaLN zeros. At step 0 a healthy block also has zero gradient in its branch weights, and here in
all block weights because the output layer starts at zero. So check after a few steps, not only at step 0.

## Accounting

- Parameters: exact for all 58 configurations. DiT-XL/2: 674,834,720 trainable, 675,129,632 with
  the frozen position embedding.
- `full_flops`: exact against PyTorch's counter for all 58. The extra terms are adaLN, timestep MLP
  and output adaLN (once per sample), and patch embedding and output layer (once per token).

| DiT-XL shape | Profiler, GMAC | Lesson formula, GMAC | Error | Authors' Gflops |
|---|---|---|---|---|
| p=2, N=256 | 118.62 | 118.38 | -0.20% | 119 |
| p=2, N=1,024 | 524.54 | 524.25 | -0.05% | 525 |
| p=4, N=64 | 29.04 | 28.80 | -0.83% | 29.1 |
| p=8, N=16 | 7.39 | 7.15 | -3.27% | |

The full count agrees with the authors' figures to their printed precision or within 0.2%.

**Hypothesis: parameters held. The 5% FLOP clause held for DiT-XL and failed for most tiny models.**
Only 11 of 54 tiny configurations are within 5%. Range of the error by token count:

| N | Error of the lesson formula | Within 5% |
|---|---|---|
| 1 | -77% to -42% | 0/6 |
| 4 | -70% to -15% | 0/12 |
| 16 | -66% to -4% | 1/18 |
| 64 | -28% to -1.6% | 5/12 |
| 256 | -5.3% to -0.8% | 5/6 |

adaLN alone costs 12d^2 FLOPs per block against 24Nd^2 for the linear layers, a ratio of 1/(2N). At
N = 16 that is 3% before any other term. At small d the timestep MLP and the embeddings matter too.
"Within 5%" needs many tokens, not only the right convention.

## Breaks

| Variant | Identity error | Round trip | Held-out loss (3 seeds) |
|---|---|---|---|
| healthy | 0 | yes | 0.070, 0.068, 0.067 |
| gate bias 0.01 | 0.0097 | yes | 0.063, 0.071, 0.066 |
| strip patches | 0 | yes | 0.093, 0.101, 0.085 |

- The gate bias breaks the exact identity but does not hurt this short training run. The identity check
  is a check of the code, not a proof of harm.
- Strip patches pass the round trip, the identity and the counts. Only the token contents show them
  before training. They cost about 0.02 to 0.03 of loss here.
- MAC convention: the formula then looks about 100% too high (exactly 2x for the full count). An error
  close to a factor of 2 points to the convention, not to a missing layer.
