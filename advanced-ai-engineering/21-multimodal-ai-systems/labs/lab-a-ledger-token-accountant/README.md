# LAB A — Stage Ledger and Token Accountant

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 21.1, 21.2).

## The situation

A service accepts images and audio. Before anyone can size it, two questions need exact
answers: how many positions does the decoder see for a given image, and where does the
time before the first output go?

## PREDICT gate

Commit `report.md` §1-2 before running anything in `experiments/`. Include the tolerance
you accept between the planned critical path and the measured first-output time, and,
by hand, the position counts for a 2160x3840 (height x width) image.

## What to build (`starter/`)

- `accountant.py`: position counts for LLaVA, LLaVA-NeXT, Qwen2-VL, BLIP-2 from the
  processor contract in `fixtures/processor_configs.json`; the Whisper 30 s frontend;
  logical KV bytes. Use Lesson 21.2. Each docstring states the rules.
- `ledger.py`: sum of spans, busy union, unledgered time, critical path, and a planned
  timeline for a request with several images.
- `fake_server.py` is given. It is a **simulation** that logs spans for one request.

## Run

```bash
cd 21-multimodal-ai-systems/labs/lab-a-ledger-token-accountant
python -m pytest tests -q                       # your starter/
python experiments/run_accountant.py            # counts for 20 sizes per config, audio lengths
python experiments/run_ledger.py --tolerance 0.05   # use your own pre-registered value
```

Results go to `results/<stamp>-<name>/{raw.jsonl,result.yaml}`.

## BREAK

Predict each outcome first, then call your accountant:
1. Qwen2-VL with 199:1, exactly 200:1, and 201:1 images.
2. A 1-pixel-high image, under every image config. Which answers look suspicious?
3. A 31 s clip. What is lost, and what would keep it?

Then find the images where your plan is furthest from the simulated server. Which time does
the ledger not explain, and what stage would you add?

## What this package covers, and what it does not

| §06 item | Here | You do on real software |
|---|---|---|
| Architecture, processor config, size and aspect ratio | hand formulas | run the real processors |
| Number of images, audio length | yes | |
| Positions, crops, patches, logical KV | yes | |
| Stage spans, critical path, sum of spans | simulated server | instrument a real image and audio request |

The §06 hypothesis says the hand formulas match **processor** counts for 20 sizes. This
package does not run a processor, so it cannot test that. Do it yourself: install the
pinned `transformers` revision in your own environment, load each processor at the Hub
revision in Lesson 21.2, count placeholders for the sizes in `fixtures/inputs.json`, and
compare with `raw.jsonl`. Record every mismatch and explain it from the source. Until then,
mark your counts "hand model, not verified against a processor". The same holds for the
edge cases: the real processor may reject or handle them differently.

The audio part covers the 30 s input contract. Audio stage spans are not simulated; record
them when you instrument a real audio request.

Record the revisions, the Hub revision of each processor config, fixture hashes
(`shasum fixtures/*`), hardware, and whether each number is executed, static, or synthetic.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` you cite.
