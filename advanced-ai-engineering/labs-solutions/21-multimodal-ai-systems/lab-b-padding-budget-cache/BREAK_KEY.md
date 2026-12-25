# LAB B key

## Planted bug: `bugged_encoder_cache.py`
The contract used to build the **key** is a `cached_property`: it is read once, on the first
`get`. The **encode** call reads the live contract. After a processor reload, a previously
seen image hashes to the old key and returns embeddings made under the old contract
(1,222 where 2,691 are expected). A new image gets the new shape but is stored under the old
tag, so switching back serves the wrong shape too. A fresh process shows nothing.

Why wrong: identity must describe how the stored value was produced. Fix: take one snapshot
of the contract per `get` and use it for both the key and the encode (corrected file here).
Re-reading the provider separately for each use would still race with a reload.

Findable by measurement: hit rate stays high across the reload, and returned embed count
differs from the count the live `max_pixels` implies.

## Cache experiment (400 requests, change at 200, 60 distinct images)
| key | hit rate | stale hits |
|---|---:|---:|
| bytes only | 0.850 | 198 |
| full contract | 0.708 | 0 |
The higher hit rate of the unsafe key is the symptom, not a benefit.

## Batching (simulated; median over 5 seeds; rule: eta gain >= 0.15, throughput loss <= 5 %, p99 not worse)
| regime | kernel | global eta / p99 ms | modality+length eta / p99 ms | seeds passing |
|---|---|---|---|---|
| sparse | dense | 0.905 / 634 | 0.998 / 478 | 1 of 5 (eta gain too small) |
| moderate | dense | 0.533 / 1,404 | 0.988 / 691 | 5 |
| moderate | masked | 0.555 / 630 | 0.988 / 625 | 2 (p99) |
| heavy | dense | 0.383 / 22,844 (throughput 9.3 rps) | 0.927 / 2,585 (19.3 rps) | 5 |
| heavy | masked | 0.381 / 1,537 | 0.930 / 2,162 | 0 (p99) |
| one-10-image | dense | 0.669 / 1,108 | 1.000 / 407 | 4 |
| one-10-image | masked | 0.669 / 556 | 1.000 / 407 | 3 |

CLM-017 is **not** uniformly supported. It holds in the moderate and heavy dense cells. It
fails in sparse (little padding to remove) and in heavy masked (padding costs nothing, so
buckets only split batches and add waiting). The verdict depends on the kernel assumption,
which is an input of the simulator, not a finding.

Limits: below saturation, throughput equals arrival rate, so the throughput condition cannot
fail there. The sparse regime does not hurt buckets' p99 here because every policy waits
the same 200 ms timeout. Time efficiency differs from position efficiency in general.

## Encoder budget
Worked example: `encode=[first]`, decoder stops at the second image's offset. A later small
item never jumps ahead of a deferred one.

## Trace questions
The README supports: overlap with the token window, not already cached, budget and encoder
cache can hold it, otherwise trim; prefix keys add `(identifier, offset)`. Everything else,
including whether padded LLaVA-NeXT tiles reach the vision tower: verify at the pinned commit.
