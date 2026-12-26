# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. The records are synthetic. There is no `bugged_*.py` here;
Lab B has one.

## Reference reconciliation

| Record | Setup | Predicted | Memory part | Unexplained | Reported |
|---|---|---|---|---|---|
| r1 | 72B, TP 8, block 16 | 83,675 | 2,146 | 0 | 81,529 |
| r2 | 72B, TP 8, block 64 | 20,918 | 536 | 0 | 20,382 |
| r3 | 72B, TP 16, block 16 | 97,543 | 2,851 | 0 | 94,692 |
| r4 | 72B, TP 16, block 64 | 24,385 | 712 | 0 | 23,673 |
| r5, r6 | 7B, TP 1, block 16 | 7,975 | 726 | 0 | 7,249 |
| r7 | 7B, TP 1, block 16 | 7,975 | 726 | **-7,250** | 14,499 |
| r8 | DeepSeek-V3, TP 16, latent spec | 26,662 | 1,957 | **2,471** | 22,234 |
| r8 | the same, uniform formula | 7,498 | 550 | **-15,286** | 22,234 |

**Hypothesis: held for r1 to r6, by construction of the records.** They contain more non-KV memory than planned and
nothing else. It fails for r7 and r8, which were made to fail. KV over the group doubles from 320 to
640 KiB per token at TP 16, because each of 16 ranks keeps one whole head of 8. Twice the GPUs give
185 concurrent requests instead of 159, not twice as many.

## The two records that do not reconcile

- **r7**: implied bytes per block are half of the prediction (458,764 against 917,504). The record was
  generated with one-byte KV although the configuration says two. The arithmetic alone shows only a factor
  of 2. Half the layers or half the heads would fit too. The dtype in the cache spec settles it.
- **r8**: implied bytes per block are 1.111 times the prediction. The page is 18,432 bytes, and it was rounded up to
  a multiple of 4,096, so 20,480 bytes. The alignment value is an **invented input** of this lab. A changed state
  size with the same ratio would fit as well. At the pinned commit, `_apply_alignment_padding` is the place to check.

The implied value is slightly above the true block size, because the last partial block is wasted.

## MLA with the uniform formula

3,997,696 bytes per block against an implied 1,249,318: 3.2 times too large. Per rank the error is smaller than the 56.9 of
Lesson 24.2, because this wrong formula also splits 128 heads over 16 ranks while record r8 keeps the
whole latent on every rank.

## max_model_len

The same pool reports 14.16 at 8,192 and 3.54 at 32,768. The sample workload achieves 48 in both cases, since its
requests are shorter than either limit. So the reported number compares configurations at one `max_model_len`. It is not
the concurrency of a workload.

## Trace: what the README supports

- T1: every attention layer is asked for its spec (CLM-011).
- T2: with at least as many KV heads as ranks, heads are partitioned. Otherwise the TP size must be a multiple of the head
  count, and each rank keeps `max(1, total_kv_heads // tp_size)` (CLM-021).
- T3: the rank-local `num_kv_heads`, `head_size`, `head_size_v`, dtype and block size. State size is
  `(head_size + head_size_v) * dtype_size` (CLM-009).
- T4: `head_size = kv_lora_rank + qk_rope_head_dim` = 576, `num_kv_heads=1`, `head_size_v=0`. Packed
  `state_content_bytes` may be substituted (CLM-010). The condition: verify at the pinned commit.
- T5: the README says only that MLA may get alignment padding. What is rounded and to what: verify at the pinned commit.
- T6: page bytes are summed per group; `num_blocks = available_memory // bytes_per_block`; concurrency is blocks over whole
  blocks per request at `max_model_len` (CLM-011). Any further difference: verify at the pinned commit.
- T7: the README gives no TP rule for the latent. Record r8 **assumes** a full copy per rank, which fits
  `num_kv_heads=1` but is an inference. Verify at the pinned commit. It matters: README section 08 and the
  833 requests of Lesson 24.3 shard the state evenly over 16 GPUs. That fits data parallelism, where each GPU holds its own requests, but
  a TP group of 16 full copies would hold about 52 requests of 8,192 tokens, not 833.
- T8: accept any of: `max_model_len` instead of real lengths, replication at high TP, or a capacity gain when KV is
  not the limiter (Lab C).
