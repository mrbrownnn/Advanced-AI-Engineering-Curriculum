# LAB B — Rebuild Three Filter Banks

**Hardware**: CPU
**Effort**: 2.5h

Spec: [README §06 LAB B](../../README.md#lab-b--rebuild-three-filter-banks) (Lesson 2.3).

## Situation

A config says "80 mel bins". Three libraries read it and build three different matrices of
the same shape. You will rebuild each matrix from its formula, so that you can prove which
one a model was trained with. You will also check whether the FFT grid is fine enough for
the filters you ask for.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/banks.py`, in this order: `hz_to_mel`, `mel_to_hz`, `mel_edges`, `filter_bank`,
`bank_stats`. Each docstring is the contract. Use numpy only.

How the three banks map to the arguments:

| Bank | scale | norm | axis | n_fft | fmin |
|---|---|---|---|---|---|
| Slaney (librosa default; Whisper) | `slaney` | `slaney` | `hz` | 400 | 0 |
| HTK (torchaudio `MelSpectrogram` default) | `htk` | `None` | `hz` | 400 | 0 |
| Kaldi | `kaldi` | `None` | `mel` | 512 | 20 |

One entry is not in Lesson 2.3: the `mel` axis for Kaldi, meaning triangle sides that are
straight against mels. Treat it as a claim to check. Read `mel-computations.cc` next to the
header that §05 pins, and write down the line that decides it.

## BREAK

1. Ask for 256 bins at `n_fft` 400. Predict the number of empty filters first. What would
   the log of an empty filter be, and what would a model see in that channel?
2. Swap Slaney and HTK. Then swap only the norm. Compare the last two columns of the swap table.

This lab has no planted bug. Lab C has one.

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| Three banks from formulas | tests check published values, a filter by hand, and invariants | |
| Match within 1e-6 of each library | `compare_libraries.py`, for librosa and torchaudio if installed; not executed by the author against them | install a pinned version and run it |
| Match with Kaldi | only the invariants | compare with the port's mel bank function; note which FFT bins it covers |
| Peak weight, empty filters, centers below 1 kHz | measured | |

Passing tests do not show that your matrix equals a library's matrix. Only the comparison does.

## Run

```bash
cd 02-spectral-features/labs/lab-b-filter-banks
python -m pytest tests -q
python experiments/run_banks.py            # writes results/<stamp>-banks/
python experiments/compare_libraries.py    # writes results/<stamp>-libraries/
```

## Submit

`report.md`, your `starter/banks.py`, and the `results/` directories you cite.
