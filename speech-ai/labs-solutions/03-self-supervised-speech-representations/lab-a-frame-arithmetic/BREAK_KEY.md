# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_stream.py` keeps a fixed overlap of r - j = 80 samples after each push. That
is the overlap between two adjacent frames. The audio not yet used by a frame can be longer:
after `ready` frames, everything from sample `ready * 320` of the buffer belongs to the next
frame, which is between 80 and 399 samples. The wrapper silently drops the difference.

10 s of noise (499 offline frames), bugged wrapper:

| Chunk | Frames | What happens |
|---|---|---|
| 160, 320, 1600, 3200 | 499 | count is right, but 240 samples are lost at the start: every later feature is shifted by 15 ms |
| 400 | 400 | 80 samples lost per push |
| 480 | 333 | 160 samples lost per push |
| 1000 | 479 | |
| 4096 | 468 | |

The largest feature difference is 5.7 to 7.5 standard deviations of a feature over time. The repaired wrapper is at
7e-5 (float32 rounding) for every chunk size, with 499 frames.

Shortest route: compare features, not only counts. Or keep a sample ledger:
samples pushed = 320 x frames + samples in the buffer. Fix:
`self.buffer = self.buffer[ready * self.jump:]`. Lost audio makes timestamps **early**, because
the frame index falls behind the audio. The 1/49 s conversion makes them late.

## Reference results

| Config | Field | Jump | Mismatch against docstring kernels, non-whole-second lengths |
|---|---|---|---|
| code kernels (two configs) | 400 | 320 | 35,760 of 47,598 = 75.1% |
| docstring kernels | 640 | 320 | 0 |

- **Hypothesis: held.** The closed form equals the recursion and the convolution stack on all 40
  probe lengths. This follows from the definition; the test guards code, not nature.
- The mismatch share is 240 / 320 = 75% in the long run: the field grew by 240 samples and the
  jump is 320. Below 640 samples every length differs (1 frame against 0).
- Whole seconds 16,000 and 32,000 show no mismatch. 400 samples would have exposed it at once.
- Counts: 399 gives 0; 400 gives 1 (docstring 0); 16,000 gives 49 in both; 16,100 gives 50 (docstring 49).
- Drift at 1/49 s per frame: 19.6 ms at the last frame of 1 s, 203.3 ms for 10 s, 1,223.7 ms for
  60 s. The lesson's 1.2245 s is for the full 60 s; the last frame starts at 59.96 s.
- Drift against the frame *centre* is 12.5 ms smaller, because a start-based time is early by that much.
