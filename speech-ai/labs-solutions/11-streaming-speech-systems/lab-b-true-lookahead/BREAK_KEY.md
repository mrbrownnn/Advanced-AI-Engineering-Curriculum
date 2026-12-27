# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. Numbers come from the reference run.

## Planted bug

`starter/bugged_stream.py` fills the convolution cache with `x`, the input of the block. The
convolution reads `h`, the block input **plus the attention output**. So the first kernel - 1
frames of each chunk are convolved with a past that lacks attention. The fix is one letter:

```python
self.conv_cache[n] = self._extend(self.conv_cache[n], h)[-keep:]
```

What the learner should see:

- The first chunk is exact, because there is no cache yet. Every later chunk is wrong.
- Three layers, kernel 5, chunk 8: the largest gap by position is 0.202 0.163 0.464 0.258 0.222
  0.192 0.097 0.054. All positions are wrong, because attention in later layers spreads the
  error over the chunk.
- With **one** layer only the first 4 positions are wrong. That is kernel - 1, and it points at the
  convolution cache.
- The lookahead probe finds nothing: the bug uses too little of the past, not the future. A
  model can be perfectly causal and still not match its training forward pass.

## Hypothesis: first clause held, second held only down to a numerical floor

Causal and chunk-bounded convolution: reach 0 at every depth and chunk size, exactly.

Symmetric convolution, kernel 15, frames before the chunk end that change:

| Layers, chunk | Measured, tol 1e-9 | Above 1e-3 | Masks | Floor L x 7 |
|---|---|---|---|---|
| 1, 16 | 7 | 7 | 7 | 7 |
| 2, 16 | 23 | 20 | 23 | 14 |
| 4, 16 | 55 | 27 | 55 | 28 |
| 12, 8 | 77 | 42 | 95 | 84 |
| 12, 16 | 79 | 42 | 183 | 84 |

- The mask reach is 16(L - 1) + 7 for chunk 16. Each extra layer spreads the leak over a whole
  chunk through attention, then 7 more frames through convolution. The floor counts convolution alone.
- At 12 layers the measurement (79) is **below** the floor (84). The dependency exists in the
  masks, but its effect falls under 1e-9 after many small weights are multiplied. A probe gives a
  lower bound on the reach, and masks give an upper bound. This toy is untrained, so where the
  effect becomes visible says nothing about a trained model.
- Correct promise to a user: the mask number. To emit the exact offline outputs the system must wait for it.

`worst_lookahead_ms` in the raw data is for the first frame of a chunk, so it includes the
wait inside the chunk: (183 + 15) x 40 = 7920 ms.

## Chunk size and history (mean of 2 seeds, token error rate on the toy task)

| Trained with | chunk 1 | 4 | 8 | 16 | full | 4, left 1 | 4, left 0 |
|---|---|---|---|---|---|---|---|
| chunks 1-8 | 0.585 | 0.374 | 0.271 | 0.218 | 0.261 | 0.547 | 1.113 |
| chunks 1-8 or full | 0.689 | 0.596 | 0.340 | 0.202 | 0.091 | 0.989 | 1.792 |
| chunks 1-8, random left | 0.657 | 0.427 | 0.317 | 0.272 | 0.351 | 0.380 | 0.483 |

- Decoding above the trained chunk size did **not** break this toy. Chunk 16 is better than 8. What
  is lost is the gain that full-context training gets at large chunks: 0.261 against 0.091.
- Unseen left context does break it: 0.374 to 1.113 at chunk 4, against 0.427 to 0.483 when
  short histories were trained. The history carries the offset of the sequence.
- The seeds differ a lot (0.278 and 0.914 for "or full" at chunk 4). Compare columns within a
  row, and do not rank the rows at small chunks from two seeds.
- Error by position in a chunk of 8 (first model, seed 0): about 0.02 for the first six frames, then
  0.139 and 0.296. The strong evidence arrives two frames late, and the last two frames do
  not see it. A right context of two frames would address that, at a cost of 80 ms.
