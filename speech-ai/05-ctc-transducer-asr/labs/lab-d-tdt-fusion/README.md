# LAB D — TDT versus RNN-T Decoding and LM Fusion

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 5.5 and 5.6).

## Situation

Two proposals are on the table. One: replace the RNN-T head by a TDT head, "it is twice as
fast". Two: subtract the internal LM during fusion, "it fixes our new product names". You
will write the decoders and the fusion rule, then find out what each claim is worth, and
against which baseline.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/greedy.py`: RNN-T and TDT greedy search as a trace of joint calls, the width
   check, the call bounds, two batching rules, and the TDT likelihood recursion.
2. `starter/fusion.py`: the fused score, its tie point, the internal-LM estimate, and
   domain-term recall.

Provided, read them: `../_shared/tdt_toy.py` has the synthetic token features, two text
domains, the toy network and the transducer beam search. `fixtures/toy_transducer.npz` holds
the trained weights; `fixtures/make_checkpoint.py` made them (about 15 s, you need not run it).

**There is no audio and no NeMo.** One encoder feeds two heads. Both heads were trained
with cross-entropy on the known alignment, not with the transducer loss. Joint calls are
exact counts for this toy. Times are NumPy on your CPU.

## BREAK

1. Decode repeated tokens (`repeated token` in `run_decoding.py`).
2. Batch utterances of very different lengths, once with a clock per utterance and once with a shared clock.
3. Feed the TDT joint into an RNN-T decoder: with no adapter, and with three ways to cut it to size.
   Which one fails loudly? Which one is quiet?
4. `run_fusion.py` has a control: shallow fusion with a constant bonus per token. Read that row before you credit ILME.

There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Decoder head, T/U slices | exact call counts, toy WER | a NeMo hybrid or TDT checkpoint and its RNN-T sibling |
| Encoder and decoder time, RTFx | measured; larger encoders simulated by scaling | profiled on your GPU |
| Duration set | `[0..4]` only | a checkpoint trained with `[0..8]` |
| Batch size | replay of single traces | a real batched decoder |
| lambda, mu, beam width, term recall | dev grid, one test run | your LM, your term list |
| 1030-wide joint in a 1025-wide path | the same mistake at 26 and 21; widths tested | the real checkpoint load |

## Run

```bash
cd 05-ctc-transducer-asr/labs/lab-d-tdt-fusion
python -m pytest tests -q
python experiments/run_decoding.py     # writes results/<stamp>-decoding/
python experiments/run_fusion.py       # writes results/<stamp>-fusion/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
