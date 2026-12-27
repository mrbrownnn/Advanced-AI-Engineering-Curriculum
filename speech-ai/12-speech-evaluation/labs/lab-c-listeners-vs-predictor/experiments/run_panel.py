"""Lab C experiment 1: honest intervals and MUSHRA screening. SIMULATED listeners.

    python experiments/run_panel.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from listening import panel_bootstrap, screen_mushra, t_interval  # noqa: E402
from panel import acr_panel, mushra_panel, population_mos  # noqa: E402

PANELS, QUALITY = 200, [3.4]
truth = float(population_mos(QUALITY)[0])
rows, summary = [], {"true_mos": truth, "acr": {}, "mushra": {}}
print(f"1. ACR, one system, true MOS {truth:.3f}, {PANELS} panels per row")
for listeners, items in ((8, 25), (25, 8), (40, 25)):
    r = []
    for k in range(PANELS):
        x = acr_panel(QUALITY, listeners, items, seed=(3, k))[0]
        cell = {"part": "acr", "listeners": listeners, "items": items, "panel": k}
        for name, (_, lo, hi) in (("t", t_interval(x)), ("t_on_listener_means", t_interval(x.mean(1))),
                                  ("bootstrap", panel_bootstrap(x, 300, k))):
            cell |= {f"{name}_width": hi - lo, f"{name}_covers": bool(lo <= truth <= hi)}
        r.append(cell)
    rows += r
    c = {k: float(np.mean([x[k] for x in r])) for k in r[0] if k.endswith(("width", "covers"))}
    summary["acr"][f"{listeners} listeners x {items} items"] = c
    print(f"   {listeners:2d} listeners x {items:2d} items: " + "; ".join(
        f"{n} width {c[n + '_width']:.2f} covers {c[n + '_covers']:.2f}" for n in ("t", "t_on_listener_means", "bootstrap")))

print(f"2. MUSHRA, 20 assessors x 12 items, two systems with true scores 72 and 66, {PANELS} panels per row")
for careless in (0, 2, 4, 6):
    r = []
    for k in range(PANELS):
        x = mushra_panel([72, 66], 20, 12, careless, seed=(5, k))
        out = screen_mushra(x["ref"], x["mid"])
        cell = {"part": "mushra", "careless": careless, "panel": k, "excluded": out,
                "careless_excluded": sum(a >= 20 - careless for a in out),
                "careful_excluded": sum(a < 20 - careless for a in out)}
        for label, sel in (("all", np.arange(20)), ("screened", np.setdiff1d(np.arange(20), out))):
            mean, lo, hi = t_interval(x["0"][sel].mean(1) - x["1"][sel].mean(1))       # one value per assessor
            cell |= {f"gap_{label}": mean, f"width_{label}": hi - lo, f"finds_{label}": bool(lo > 0),
                     f"ref_{label}": float(x["ref"][sel].mean())}
        r.append(cell)
    rows += r
    c = {k: float(np.mean([x[k] for x in r])) for k in r[0] if k not in ("part", "panel", "excluded")}
    summary["mushra"][f"{careless} careless"] = c
    print(f"   {careless} careless: excludes {c['careless_excluded']:.2f} careless and {c['careful_excluded']:.2f} careful; "
          + "; ".join(f"{n}: gap {c['gap_' + n]:.2f}, width {c['width_' + n]:.1f}, finds it {c['finds_' + n]:.2f}, "
                      f"reference {c['ref_' + n]:.0f}" for n in ("all", "screened")))
path = labkit.write_run(LAB, "panel", rows, {
    "question": "Which interval covers the true MOS, and what does post-screening remove?",
    "workload": {"configuration": f"{PANELS} simulated panels per cell; MUSHRA with 0-6 careless assessors"},
    "aggregated_metrics": summary,
    "confidence": {"method": "coverage has a standard error of about 0.015 at 0.95", "confidence_level": None, "intervals": {}},
    "known_limitations": ["simulated listeners; the variance components are assumptions in panel.py"]})
print(f"wrote {len(rows)} rows to {path}")
