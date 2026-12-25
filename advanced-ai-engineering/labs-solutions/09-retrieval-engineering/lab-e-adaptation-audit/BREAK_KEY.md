# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference results (3 worlds x 90 held-out queries, exact search, nDCG@10)

| arm | full truth | original pool | expanded pool | Hole@10 (original) | general domain | fixed BM25 pool |
|---|---|---|---|---|---|---|
| none | 0.289 | 0.487 | 0.350 | 0.000 | 0.548 | 0.298 |
| random | 0.522 | 0.571 | 0.631 | 0.565 | 0.448 | 0.403 |
| hard | 0.485 | 0.491 | 0.587 | 0.633 | 0.430 | 0.390 |
| hard-filtered | 0.516 | 0.520 | 0.626 | 0.621 | 0.440 | 0.406 |
| hard-audited | 0.523 | 0.545 | 0.635 | 0.617 | 0.454 | 0.410 |
| margin-mse | 0.291 | 0.360 | 0.350 | 0.781 | 0.396 | 0.295 |

**The hypothesis was rejected, on both parts.**

- Audited hard minus random: +0.001 [-0.015, +0.016]. No gain over random negatives.
- General domain, audited minus none: -0.094 [-0.119, -0.067]. The declared margin was 0.05.

What the data does support:

- Adaptation itself works on the target domain: random minus none +0.233 [+0.210, +0.255].
- Unaudited hard negatives hurt: hard minus random -0.037 [-0.051, -0.023]; the audit repairs that:
  audited minus hard +0.038 [+0.024, +0.051]. The teacher filter repairs most of it.
- Decision: do not ship one adapted encoder for both domains. Route by domain, or keep the old encoder
  until the general-domain loss is fixed (for example by mixing in general training queries).

## Expected answers

- False-negative rate in the mined lists by rank (200 labels per band and world): 0.31-0.36 at ranks
  1-3, 0.15-0.19 at 4-10, 0.11-0.13 at 11-30. With 0.172 the chance of at least one among three is
  0.432, if they were independent. They are not: topics repeat.
- Judgment pool: the original pool was built from BM25 and the old encoder, so the old encoder has no
  holes. It shows random minus none as +0.084 instead of +0.233. It also ranks audited below random
  (-0.026 [-0.047, -0.006]); after expansion the difference is gone (+0.004 [-0.015, +0.025]).
- Margin-MSE: loss falls from 0.363 to 0.019 while held-out nDCG stays at the starting level. The
  teacher noise alone gives 2 x 0.12^2 = 0.029 squared error per margin, so the student ends below the
  noise floor: it fits teacher noise. It also sees only its own three hard negatives, not the shared
  columns. This is a result for this setup, not a verdict on the method.
- New query vectors on old document vectors: 0.312 for random, against 0.522 after re-encoding 600
  articles. Encoder and index must be released and rolled back as a pair.
- Fixed BM25 pool: random gains 0.105 in the same pool. The larger gain in full search also comes from
  new candidates.
- Duplicate of the positive: loss 0.143 -> 0.767, and the copy gets gradient +9.29 while the positive
  gets -10.72. The two almost cancel in effect. Masking restores the clean numbers.
- Competitor at 0.6: it takes 55% / 88% / 99% of the push at scale 5 / 20 / 50. If it is relevant,
  a lower temperature makes the wrong lesson louder.

Limits: a word-vector encoder, one training run per arm and world, hyperparameters not tuned, simulated
teacher and labels. The intervals cover queries, not training seeds.
