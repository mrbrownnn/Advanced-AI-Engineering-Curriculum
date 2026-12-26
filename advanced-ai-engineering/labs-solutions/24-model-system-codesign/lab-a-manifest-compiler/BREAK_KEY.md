# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. There is no `bugged_*.py` here; Lab B has one.

## BREAK 1: DeepSeek-V3 through the GQA path

The reference raises `RepresentationError`, because `kv_lora_rank` is set. Without the check the
formula returns 2 x 61 x 128 x 128 x 2 = 3,997,696 bytes/token (3.81 MiB). The retained state is
70,272 bytes/token (68.625 KiB), so the wrong number is 56.9 times too large.

## BREAK 2: two seeds

Eight seeds, 28 pairs, tolerance 0.05 on the largest gap (class mix, or prompt or output length per class).

| n | Independent draws: pairs inside tolerance, worst gap | Matched generator |
|---|---|---|
| 100 | 0%, 0.364 | 100%, 0 |
| 400 | 0%, 0.141 | 100%, 0 |
| 1,600 | 11%, 0.111 | 100%, 0 |
| 6,400 | 93%, 0.057 | 100%, 0 |

With n = 400 the mean request size of the independent generator ranges from 5,366 to 6,624
tokens across seeds. That 23% spread in offered work would be blamed on the architecture.
The matched generator has gap 0 **by construction**: it always uses the same quantiles. What
the seed still changes is order, pairing of prompt with output, and arrival times.

## Reference compile

| Config | Parameters | Published minus computed | GB / GiB | KiB/token |
|---|---|---|---|---|
| Qwen2.5-72B | 72,706,203,648 | 0 | 145.41 / 135.43 | 320 |
| 72B MHA counterfactual | 82,102,591,488 | not published | 164.21 / 152.93 | 2,560 |
| Qwen2.5-7B | 7,615,616,512 | 0 | 15.23 / 14.19 | 56 |
| DeepSeek-V3 | 671,026,419,200 | README gives 671B, rounded | 688.57 / 641.29 stored | 68.625 |

The DeepSeek-V3 bytes are the stored checkpoint bytes from README section 08. They are not
parameters times one dtype, because the checkpoint mixes dtypes.

**Hypothesis: held.** Both exact published totals are reproduced. Capacity ratio on 8 GPUs:

| Context | GQA | MHA | Ratio |
|---|---|---|---|
| 2,048 | 653 | 78 | 8.37 |
| 8,192 | 163 | 19 | 8.58 |
| 32,768 | 40 | 4 | 10.0 |

Before rounding down, the ratio is the same at every context: 8 x 408.57 / 391.07 = 8.36.
The rest is rounding, which hurts the small batch more. A learner who explains the growth from
8.37 to 10.0 by "longer contexts favour GQA" has mistaken rounding for a mechanism.

## Expected answers

- Cells without a number: Qwen2.5-7B at TP 8 and 16 (28 query heads do not divide), and
  DeepSeek-V3 at every TP above 1 (the README gives no rule for the latent).
- Physical bytes at TP 16 for the 72B config are 655,360 per token, twice the logical value.
- Not matched by the generator: prefix sharing, tenant mix, bursts beyond Poisson, and any
  correlation between prompt and output length.
- A profiler replaces the three `step_time_*` entries and, in practice, `step_hbm_bytes`.
