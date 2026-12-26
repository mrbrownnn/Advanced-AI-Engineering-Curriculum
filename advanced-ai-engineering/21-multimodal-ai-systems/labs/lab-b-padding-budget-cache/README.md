# LAB B — Padding, Buckets, Encoder Budget, and Cache Identity

**Hardware**: CPU
**Effort**: 3.5h (source trace 2h, counted separately)

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 21.3).

## The situation

A server batches text requests, single images and five-image requests. Much of each batch
is padding. A colleague proposes shape buckets. Separately, the team raised `max_pixels`
on a running server, and some requests afterwards look as if nothing had changed.

## PREDICT gate

Commit `report.md` §1-2 before running anything in `experiments/`. For each regime in
`fixtures/rules.json` (sparse, moderate, heavy, one-10-image-mix) say whether bucketing
will pass the rule in that file, for both cost kernels. Edit the thresholds only before
you run.

## What to build (`starter/`)

- `padding.py`: padded slots and padding efficiency.
- `encoder_budget.py`: which items get encoded this step, and where decoder tokens stop.
- `cache_keys.py`: processor, encoder-output and prefix-cache keys.
- `batching.py`: the three policies and the decision rule.
- `sim.py` is given. It is a **simulation**: one device, assumed per-crop and per-position
  costs. `kernel="dense"` pays for padding; `kernel="masked"` does not. Neither is a
  measurement of a real kernel.

## BREAK

1. Run the sparse regime: buckets wait to fill. Who pays?
2. One 10-image request type inside a text-heavy mix.
3. Change `max_pixels` without changing the key (`experiments/run_cache.py`).
4. `starter/bugged_encoder_cache.py` is the cache the server runs. It uses your
   `encoder_key`, looks complete, and returns plausible embeddings. It has one real bug.
   Find it by logging what it serves (counts, hits) across a config reload, then fix it in
   place. `tests/test_break.py` stays red until you do.

## Run

```bash
cd 21-multimodal-ai-systems/labs/lab-b-padding-budget-cache
python -m pytest tests -q
python experiments/run_batching.py
python experiments/run_cache.py
```

## What this package covers, and what it does not

| §06 item | Here | You do elsewhere |
|---|---|---|
| Batching policy, request mix, arrival rate | simulator | |
| Encoder budget | scheduling rule and tests | vary `E` in the pinned vLLM if you can run it |
| Cache key schema, processor configuration, stale hits, hit rate | yes (in memory) | |
| Padding per dimension, queue residence, TTFT percentiles, throughput | simulated | measured stage time on real hardware |

### Source trace (required, on your own)

At the revisions pinned in the module README §05, and without guessing:
1. In `Scheduler._try_schedule_encoder_inputs`, list each condition that stops an item
   from being scheduled. Where does your `schedule_encoder` differ?
2. In `MultiModalHasher.hash_kwargs` and `_gen_mm_extra_hash_keys`, list what enters the
   key. Which of your contract fields are covered elsewhere, and which not at all?
3. Do padded LLaVA-NeXT tiles reach the vision tower? Follow
   `_pad_for_batching` into the model's feature extraction. Answer with file and symbol.

State what you inspected statically and what you executed. Mark the rest `TODO_VERIFY`.

## Submit

`report.md` (sections 1-2 committed first), `starter/`, the cited `results/`, your trace notes.
