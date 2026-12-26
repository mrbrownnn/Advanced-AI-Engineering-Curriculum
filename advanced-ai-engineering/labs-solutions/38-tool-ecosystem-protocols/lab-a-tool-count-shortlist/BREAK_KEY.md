# LAB A — Instructor Key

Open only after the learner submits. No planted bug in this lab.

## Reference run (CPU; synthetic catalog; 8 seeds, 288 episodes per cell)

recall@K, BM25, original descriptions:

| Catalog | K | N=5 | 10 | 20 | 40 | 80 | 160 |
|---|---:|---:|---:|---:|---:|---:|---:|
| distinct | 3 | 0.91 | 0.75 | 0.67 | 0.60 | 0.55 | 0.47 |
| distinct | 7 | 1.00 | 0.93 | 0.85 | 0.72 | 0.62 | 0.56 |
| neardup | 3 | 0.94 | 0.87 | 0.81 | 0.75 | 0.62 | 0.46 |
| neardup | 7 | 1.00 | 0.96 | 0.91 | 0.84 | 0.78 | 0.65 |

- Recall falls as N grows at fixed K, as CLM-070 expects for the retrieval factor.
- The near-duplicate catalog keeps **higher** recall at N >= 10 (except K=3 at
  N=160), not lower. Its queries carry one more content word (the qualifier), which
  gives BM25 more to match. Do not read this as evidence about real catalogs. It
  also says nothing about CLM-067, which is about a model's choice accuracy.
- SIMULATED (toy chooser), all tools loaded: end-to-end 0.47, 0.39, 0.28, 0.23,
  0.16, 0.12 (distinct) and 0.63, 0.50, 0.36, 0.25, 0.16, 0.12 (neardup); knee 5
  at tolerance 0.05 for both. The fall follows from the chooser: each extra tool is
  one more noisy score. It cannot test the knee hypothesis. A real model can.

Descriptions at N=40 (token proxy: name + description only, about 5 to 6 tokens per
tool original, 10 to 11 compact, 42 to 45 full):

| Catalog | Variant | recall@7 gain | added tokens/call, all loaded | SIMULATED net USD |
|---|---|---:|---:|---:|
| distinct | compact | +0.279 | 200 | +0.369 |
| distinct | full | +0.279 | 1,480 | +0.442 |
| neardup | compact | +0.163 | 200 | +0.334 |
| neardup | full | +0.163 | 1,560 | +0.634 |

Compact keeps all of the full rewrite's recall gain. This follows from the
generator: compact already contains the object synonym, which is what BM25 needs;
the extra words in `full` do not change the ranking much. It is not support for
CLM-069, which concerns task success. The net values use a simulated success delta
and delta_steps = 0, so they only check the arithmetic.

## Expected answers

- Loading all 240 fixture tools: 227,806 tokens, 1.14 of a 200K window; n_max = 20
  at a 10% share.
- Recall flat while end-to-end falls places the loss in choice or arguments.
- A rewrite can raise success and still be rejected: definitions are re-sent every turn.
- A valid model run states model, revision, seeds, tolerance fixed in advance, and
  uncertainty clustered by gold tool (queries for one tool are not independent).
  There are only 5 gold tools per seed, so n of gold tools is 40.
