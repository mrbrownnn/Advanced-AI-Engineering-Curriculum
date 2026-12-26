# LAB A key

No planted bug in this lab. Reference results below are from this package (simulation and
hand model). No real processor was run.

## Counts
1920x1080: LLaVA-1.5 576, LLaVA-NeXT 1,948, Qwen2-VL 1,222 / 2,691, BLIP-2 32.
These equal the Lesson 21.2 table. Agreement with a real processor is **not tested** here.

## Edge cases (hand model)
- Qwen2-VL: 199:1 and 200:1 accepted, 201:1 raises.
- 1-pixel-high: Qwen2-VL rounds one side to 0, then the `min_pixels` branch lifts it to 28
  (only within the ratio limit). LLaVA-NeXT can compute zero unpadded rows, so only the base
  features remain (576): the image content is effectively gone. LLaVA-1.5 still says 576.
  Verify these against the pinned source; real code may guard or round differently.
- 31 s: 1,500 encoder positions, 1 s dropped, 2 chunks needed to keep it.

## Critical path (simulated, 20 seeds, tolerance 5 %)
| images | workers | planned ms | measured median ms | max rel. error |
|---:|---:|---:|---:|---:|
| 1 | 1 | 335 | 340.8 | 4.1 % |
| 2 | 1 | 430 | 442.2 | 5.0 % |
| 4 | 1 | 620 | 646.2 | 5.0 % |
| 8 | 1 | 1,000 | 1,052.7 | 5.8 % |
| 4 | 2 | 620 | 645.5 | 5.2 % |
| 8 | 2 | 1,000 | 1,046.9 | 5.4 % |

So at 5 % the hypothesis **fails** for some multi-image cells. The cause is time between
preprocessing and encoding that no stage declares (the simulator adds a per-image copy of
about 6 ms). `unledgered_ms` grows with image count when the gap lands on the critical
path. The fix is to add a transfer stage to the ledger, not to widen the tolerance after
the fact. The gap and its size are a property of this simulator.

With 1 image the sum of spans is *below* measured time (idle gap); with more images it is
far above it (overlap). Neither sum nor plan replaces the measured timestamps.

A second worker changes nothing here: the encoder is the bottleneck.
