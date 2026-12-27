# LAB A — Token Contract Audit from Pinned Code

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 4.1 and 4.4).

## Situation

Your team chose a codec from a table of headline numbers. The storage plan, the language
model budget and the timestamp map all use those numbers. You will recompute each one from
the strides, sample rate, levels and codebook size, and find which headlines do not hold.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/contract.py`: the rates of a contract, the padded frame count, EnCodec's
bandwidth rule, the headline audit, and a check of a code tensor's shape.

Provided, read them:

- `../_shared/codec_cards.py`: what the pinned code declares for EnCodec 24 kHz, DAC and
  Mimi, and the quoted headlines. The values are copied from the module README.
- `../_shared/sim_codec.py`: a stand-in codec. It pads and strides like an encoder, so its
  tensor **shapes** are real. Its code **values** mean nothing.

## BREAK

The experiment runs all three breaks. Explain each result in the report.

1. A 10.003 s clip. Compare the padded count with `floor(N / H)`. For which codec does the
   extra 3 ms change nothing, and why?
2. A bandwidth between supported points (5 kbps). What is delivered?
3. Mimi with 32 levels in place of 8. Which rates change and which do not?

There is no planted bug in this lab. The one for this module is in LAB E.

## Coverage of the spec

| §06 item | Here | Left for the real code |
|---|---|---|
| Manifest: r, frame duration, Q, log2 K, B, T | recomputed from cards | open each pinned file and confirm every card value |
| Bandwidth and served level count | exact rule | call the library and print the level count |
| Durations 1, 10, 10.003 s | shapes from the stand-in codec | encode real clips and print the tensor shapes |
| Code content | not covered | needs the checkpoints |

To finish the audit, check out the three commits named in the cards. Fill in your own card
from the code, then compare it with ours. Some fields say `None` or carry a note: the module
README does not state them, so read them yourself.

## Run

```bash
cd 04-neural-audio-codecs/labs/lab-a-token-contract-audit
python -m pytest tests -q
python experiments/run_audit.py     # writes results/<stamp>-audit/
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
