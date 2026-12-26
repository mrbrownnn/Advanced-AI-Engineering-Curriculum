# LAB C — Data and Preference Optimization

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 19.4-19.5).

The last experiment, `run_poison.py`, needs your `gate.py` from Lab D. Do it after that lab.
Everything else here stands alone.

## Situation

You have 260 mined tickets with corrected answers. Some came through an open partner form.
Some are re-submissions of tickets that are also in your evaluation set. You will build a
training set you can defend, write the losses that train on it, and find out which of four
popular claims about SFT, DPO, and GRPO hold on a model small enough to measure fully.

The model is a toy with about 100,000 parameters. Training, sampling, and gradients are real.
The tickets are synthetic, and the number of planted copies is an assumption.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/data.py`: n-gram similarity, a contamination scan, and a filter with a manifest.
2. `starter/losses.py`, from top to bottom: aligned log probabilities, the response mask, the
   masked loss and loss share, the DPO loss with its gradient on paper, GRPO advantages and
   the clipped loss, and KL to a reference.

Read the alignment rule at the top of `losses.py` first. Most errors in this lab are off by
one position. `../_shared/toylm.py` has its own response-only training loop for the other
labs. Write yours from the definition, not from that code.

## BREAK

1. Planted bug: `starter/bugged_collator.py` builds SFT batches faster than a loop. The loss
   goes down and looks healthy. Something in the trained model is wrong. Find it by
   measuring outputs and labels, then fix the file in place. `tests/test_break.py` stays red
   until you do.
2. `run_sft.py` trains with another chat template, and without the loss mask.
3. `run_poison.py` adds 50 trigger examples in a sandbox and asks your release gate about
   them, without and with the trigger.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Dedup, trust filter, cutoff day, manifest | complete | embedding near-duplicates, your lineage IDs |
| SFT with and without mask, template variant | real training, 3 seeds | a diff against your serving tokenizer |
| DPO at three beta values | one seed, two optimizers | 2,000 real pairs (guided practice) |
| GRPO, KL on and off, normalization, zero-variance filter | two seeds | a real verifiable task |
| KL to reference and to base | the same model here: the start policy | they differ after SFT; log both |
| Poisoning and the gate | sandbox, 3 seeds | provenance controls on your sources |

## Run

```bash
cd 19-model-adaptation/labs/lab-c-data-preference-optimization
python -m pytest tests -q
python experiments/run_sft.py       # writes results/<stamp>-sft/ (about 10 s)
python experiments/run_dpo.py       # writes results/<stamp>-dpo/
python experiments/run_grpo.py      # writes results/<stamp>-grpo/ (about 10 s)
python experiments/run_poison.py    # after Lab D; writes results/<stamp>-poison/
```

## Submit

`report.md`, your `starter/` with the repaired collator, and the `results/` directories you cite.
