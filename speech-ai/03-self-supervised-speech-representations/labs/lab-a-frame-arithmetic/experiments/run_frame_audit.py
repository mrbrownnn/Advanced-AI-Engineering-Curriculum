"""Lab A: audit three configs, measure timestamp drift, and compare streaming with offline.

    python experiments/run_frame_audit.py
"""
import json
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_stream import StreamingFrontEnd  # noqa: E402
from convstack import DOC_KERNELS, KERNELS, STRIDES, ConvStack  # noqa: E402
from frontend import audit, closed_form, frame_count, rate_drift_ms, receptive_field  # noqa: E402

torch.set_num_threads(1)
rows, summary = [], {}
g = torch.Generator().manual_seed(0)
probe = [399, 400, 16000, 16100] + torch.randint(400, 48000, (36,), generator=g).tolist()

print("config                  field  jump  closed form = recursion = convolution   vs docstring kernels")
for cfg in json.loads((LAB / "fixtures" / "configs.json").read_text()):
    ks, ss = cfg["conv_kernel"], cfg["conv_stride"]
    r, j = receptive_field(ks, ss)
    model = ConvStack(ks, ss, channels=2, norm=cfg["feat_extract_norm"])
    wrong = 0
    for n in probe:
        with torch.no_grad():
            real = model(torch.zeros(1, n)).shape[1] if n >= r else 0
        counts = (closed_form(n, r, j), frame_count(n, ks, ss), real)
        wrong += len(set(counts)) > 1
        rows.append({"part": "count", "config": cfg["name"], "samples": n, "closed": counts[0],
                     "recursion": counts[1], "convolution": counts[2]})
    a = audit(ks, DOC_KERNELS, ss, range(400, 48000))
    share = a["other"][1] / a["other"][0]
    summary[cfg["name"]] = {"field": r, "jump": j, "closed_form_errors": wrong, "docstring_mismatch_share": share,
                            "whole_second_mismatches": a["whole_second"][1], "first_mismatch": a["first_mismatch"]}
    print(f"{cfg['name']:22s} {r:6d} {j:5d}  {len(probe) - wrong}/{len(probe)} lengths agree"
          f"                  {a['other'][1]}/{a['other'][0]} = {share:.4f}, whole seconds {a['whole_second'][1]}")

r, j = receptive_field(KERNELS, STRIDES)
print("\nclip s   last frame   late by (ms) at 1/49 s per frame")
for seconds in (1, 10, 60):
    last = frame_count(16000 * seconds, KERNELS, STRIDES) - 1
    d = rate_drift_ms(last, j, 49)
    rows.append({"part": "drift", "seconds": seconds, "last_frame": last, "late_ms": d})
    print(f"{seconds:6d} {last:12d} {d:14.1f}")
    summary[f"drift_ms_{seconds}s"] = d

model, wave = ConvStack(channels=4, seed=1), torch.randn(160000, generator=g)
with torch.no_grad():
    offline = model(wave[None])[0]
print("\nchunk    streamed / offline frames   largest feature difference (in standard deviations of a feature over time)")
for chunk in (160, 320, 400, 480, 1000, 1600, 3200, 4096):
    s, out = StreamingFrontEnd(model, KERNELS, STRIDES), []
    for i in range(0, len(wave), chunk):
        out += s.push(wave[i:i + chunk])
    diff = max(float((f - o).abs().max()) for (_, f), o in zip(out, offline)) / float(offline.std(0).mean())
    rows.append({"part": "stream", "chunk": chunk, "frames": len(out), "offline": len(offline), "max_diff": diff})
    print(f"{chunk:5d} {len(out):12d} / {len(offline)} {diff:24.2e}")

path = labkit.write_run(LAB, "frame-audit", rows, {
    "question": "Does the closed form hold, and how often do the docstring kernels disagree with the code kernels?",
    "workload": {"configs": 3, "audit_lengths": "every integer in [400, 48000)", "probe_lengths": len(probe)},
    "aggregated_metrics": summary,
    "known_limitations": ["toy convolution stacks with random weights; no released checkpoint was loaded"]})
print(f"\nwrote {len(rows)} rows to {path}")
