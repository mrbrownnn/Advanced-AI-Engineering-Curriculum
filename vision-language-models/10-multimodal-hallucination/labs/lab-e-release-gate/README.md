# LAB E — Release Gate for a Training-Side Mitigation

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 10.7).

## Situation

A preference-tuned checkpoint is ready to ship. The release note says "45% less hallucination".
You own the gate. You decide with intervals over images, on the same length, the same parser and
the same yes-ratio, and you also look at what the tuning broke.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Everything is in `starter/gate.py`:

1. the paired effect with an interval that resamples images;
2. the relative reduction, and the share of a change that length explains;
3. a verdict per rule with four states: pass, fail, unclear, missing;
4. the gate, which ships only when every rule passes.

The experiment imports your finished **LABs A, B, C and D** (CHAIR, parsers and metrics, label sets,
matched bias). It compares two toy checkpoints. `tuned` was really made from `base` by preference
tuning (DPO) in `../_shared/make_checkpoints.py`. Read `preference_tune` to see what was preferred.
Two properties were put in on purpose: captions with fewer absent objects win, and answers are full
sentences. What this did to length, recall, yes-ratio and arithmetic was not chosen. **All numbers are about these toys.**

The rules at the top of `run_gate.py` are fixed before the run. Read them for your prediction. Would you set the same limits?

## BREAK

1. Score the tuned model with the stated-answer parser (`lmms`). What would the dashboard say?
2. Quote only the relative reduction. List what it hides.

## Coverage of the spec

| §06 item | Here | Left for the real thing |
|---|---|---|
| Checkpoint against base | two toy checkpoints, one tuning seed | a public tuned checkpoint and its base |
| POPE on two label sets, fixed parser | adversarial split, simulated label errors | POPE and RePOPE files, all splits, your parser and harness pins |
| CHAIR at matched length, length cap | caps 16 and 48 tokens, matched on mentions and on distinct objects | production-length captions |
| Blind control | no image tokens | the same on your VLM |
| Text-only regression | 140 small questions | a real text benchmark |

## Run

```bash
cd 10-multimodal-hallucination/labs/lab-e-release-gate
python -m pytest tests -q
python experiments/run_gate.py    # writes results/<stamp>-gate/
```

The experiment needs CPU `torch`; the tests do not.

## Submit

`report.md` with the ship decision, your `starter/`, and the `results/` directories you cite.
