"""Count positions and logical KV for every config x 20 image sizes, plus audio lengths.

    python experiments/run_accountant.py
Compare the "positions" column with the real processor's placeholder count (README).
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from accountant import account, logical_kv_bytes, whisper_frontend  # noqa: E402

configs = json.loads((LAB / "fixtures" / "processor_configs.json").read_text())
inputs = json.loads((LAB / "fixtures" / "inputs.json").read_text())
rows = []
for name, cfg in configs.items():
    if name.startswith("_"):
        continue
    for h, w in inputs["image_sizes_hw"]:
        try:
            r = account(h, w, cfg)
            row = {"config": name, "h": h, "w": w, "positions": r["positions"], "crops": r["crops"],
                   "encoder_patches": r["encoder_patches"],
                   "kv_mib": logical_kv_bytes(r["positions"], inputs["decoder"]) / 2**20}
        except ValueError as e:
            row = {"config": name, "h": h, "w": w, "error": str(e)}
        rows.append(row)
for s in inputs["audio_seconds"]:
    rows.append({"config": "whisper", "seconds": s, **whisper_frontend(s)})

big = {r["config"]: r.get("positions") for r in rows if r.get("h") == 1080 and r.get("w") == 1920}
print("1920x1080 positions:", big)
path = labkit.write_run(LAB, "accountant", rows, {
    "question": "Decoder-visible positions and logical KV per processor contract.",
    "workload": {"fixtures": "processor_configs.json, inputs.json"},
    "aggregated_metrics": {"positions_1920x1080": big},
    "known_limitations": ["hand model only; no real processor was run by this script"],
})
print(f"wrote {len(rows)} rows to {path}")
