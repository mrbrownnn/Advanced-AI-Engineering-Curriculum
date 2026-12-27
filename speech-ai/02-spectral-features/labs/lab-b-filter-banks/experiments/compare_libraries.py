"""Lab B experiment 2: your banks against the installed libraries.

librosa and torchaudio are optional and are not lab dependencies. A library that is not
installed is reported as "not installed", never as a match. Not executed by the author
against either library.

    python experiments/compare_libraries.py
"""
import importlib
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from banks import filter_bank  # noqa: E402


def librosa_bank(lib, n_mels, scale, norm):
    return lib.filters.mel(sr=16_000, n_fft=400, n_mels=n_mels, htk=scale == "htk", norm=norm)


def torchaudio_bank(lib, n_mels, scale, norm):
    return lib.functional.melscale_fbanks(201, 0.0, 8000.0, n_mels, 16_000, norm=norm, mel_scale=scale).numpy().T


rows = []
for name, build in (("librosa", librosa_bank), ("torchaudio", torchaudio_bank)):
    try:
        lib = importlib.import_module(name)
    except ImportError:
        rows.append({"library": name, "status": "not installed"})
        print(f"{name}: not installed, nothing compared")
        continue
    for n_mels in (80, 128):
        for scale in ("slaney", "htk"):
            for norm in ("slaney", None):
                gap = float(np.abs(filter_bank(n_mels, 400, scale=scale, norm=norm) - build(lib, n_mels, scale, norm)).max())
                rows.append({"library": name, "version": lib.__version__, "n_mels": n_mels, "scale": scale,
                             "norm": norm, "max_difference": gap, "status": "compared"})
                print(f"{name} {lib.__version__} n_mels={n_mels} {scale}/{norm}: max difference {gap:.2e}")
path = labkit.write_run(LAB, "libraries", rows, {
    "question": "Does each bank match its library within 1e-6?",
    "aggregated_metrics": {"compared": sum(r["status"] == "compared" for r in rows)},
    "known_limitations": ["the Kaldi matrix must be compared by hand; see the README"]})
print(f"wrote {len(rows)} rows to {path}")
