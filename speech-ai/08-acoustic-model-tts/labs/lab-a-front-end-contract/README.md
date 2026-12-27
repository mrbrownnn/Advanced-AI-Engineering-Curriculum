# LAB A — Front-End Contract Audit

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 8.1).

## Situation

A listener reports a wrong word. Was the word already wrong in the normalized text, wrong in
the phoneme string, unknown to the model, or right until the audio was made? You will build the
audit that answers this from logs, before any audio exists. Then you will use it to check what a
phonemizer upgrade, an ASCII step, and a punctuation policy do to a frozen model.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/audit.py`:

1. the length budget: blank interspersing and frames per utterance;
2. the symbol contract: encoding that reports unknown symbols, a two-way inventory check, and a
   word-by-word drift check between two releases;
3. fault attribution: the earliest stage at which a sentence went wrong, the front-end share of
   audible errors, and rates per category.

Provided, read it: `starter/frontend.py` has the synthetic sentences with the words a careful
reader would say, two normalizers, a toy phonemizer in releases "1.0" and "1.1", and a simulated
listener. **None of these is a real tool.** The "assisted" normalizer is a random error process with
an assumed rate. The heard words are simulated from an assumed acoustic error rate.

This decides how to read the result. The category mix and the normalizer's gaps set how many
front-end faults exist. The acoustic error rate sets what they compete with. The experiment sweeps
that rate, so look for the rate at which the hypothesis stops being true.

## BREAK

1. Upgrade the phonemizer to "1.1". Compare the inventory check with the drift check. Which changed
   words does the inventory check miss?
2. Feed the names José, Zoë, and 李 with the ASCII step on and off. Where does each one fail?
3. Strip punctuation at inference only. Which of your checks notices? Does the word error rate?

## Coverage of the spec

| §06 item | Here | Left for real tools |
|---|---|---|
| Rule-based vs assisted normalizer | rules run for real; assisted is simulated | your normalizer and an LLM |
| Phonemizer version, ASCII step, punctuation | toy phonemizer | two pinned eSpeak versions, `convert_to_ascii` |
| Error rate per category | experiment | a 200-sentence set from your product |
| Symbol inventory vs training filelist | generated filelist | the checkpoint's own filelist |
| Share of round-trip errors from the front-end | simulated listener | synthesis plus ASR, same attribution code |

## Run

```bash
cd 08-acoustic-model-tts/labs/lab-a-front-end-contract
python -m pytest tests -q
python experiments/run_audit.py     # writes results/<stamp>-audit/
```

## Submit

`report.md`, `starter/audit.py`, and the `results/` directory you cite.
